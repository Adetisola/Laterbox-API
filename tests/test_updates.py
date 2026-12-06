import concurrent.futures
import hashlib
import hmac
import json
import threading
import time

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
import httpx
import jwt

import api
import security
from tests.test_security import _generate_rsa_jwk, _mint_appcheck_token
import updates


def _generate_pem_keypair():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    return private_key, pem


class _FakeGitHubClient:
    def __init__(self, handler):
        self._handler = handler

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def request(self, method, url, headers=None, **kwargs):
        return self._handler(method, url, headers or {}, kwargs)

    def get(self, url, headers=None, **kwargs):
        return self._handler("GET", url, headers or {}, kwargs)

    def post(self, url, headers=None, **kwargs):
        return self._handler("POST", url, headers or {}, kwargs)


def _sample_release_json(tag="v1.0.54", asset_id=9001, manifest_asset_id=9002):
    return {
        "id": 555001,
        "tag_name": tag,
        "name": f"Laterbox {tag}",
        "body": "## What's Changed\n- Private repo update support",
        "html_url": f"https://github.com/Adetisola/Laterbox/releases/tag/{tag}",
        "published_at": "2026-11-18T12:00:00Z",
        "draft": False,
        "prerelease": False,
        "assets": [
            {
                "id": asset_id,
                "name": "Laterbox-ARM64.apk",
                "size": 61416178,
                "content_type": "application/vnd.android.package-archive",
                "url": f"https://api.github.com/repos/Adetisola/Laterbox/releases/assets/{asset_id}",
                "browser_download_url": f"https://github.com/Adetisola/Laterbox/releases/download/{tag}/Laterbox-ARM64.apk",
            },
            {
                "id": asset_id + 10,
                "name": "Laterbox-ARM64-1.0.53-to-1.0.54.patch",
                "size": 4500000,
                "content_type": "application/octet-stream",
            },
            {
                "id": manifest_asset_id,
                "name": "delta-manifest.json",
                "size": 512,
                "content_type": "application/json",
            },
        ],
    }


def _sample_manifest_json(version="1.0.54"):
    return {
        "schemaVersion": 1,
        "targetVersion": version,
        "targetVersionCode": 154,
        "generatedAt": 1795019293000,
        "patches": [
            {
                "architecture": "arm64-v8a",
                "architectureLabel": "ARM64 (arm64-v8a)",
                "baseVersion": "1.0.53",
                "baseVersionCode": 153,
                "baseApkSha256": "a" * 64,
                "targetApkFilename": "Laterbox-ARM64.apk",
                "targetApkSha256": "b" * 64,
                "targetApkSize": 61416178,
                "patchFilename": "Laterbox-ARM64-1.0.53-to-1.0.54.patch",
                "patchSha256": "c" * 64,
                "patchSize": 4500000,
                "patchAlgorithm": "BSDIFF40",
            }
        ],
    }


def _configure_appcheck_env(monkeypatch):
    security.reset_jwks_cache()
    priv, jwk = _generate_rsa_jwk("kid-updates")
    monkeypatch.setattr(security, "_fetch_appcheck_jwks", lambda: {"keys": [jwk]})
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "936855916350")
    monkeypatch.setenv(
        "MOVIEBOX_APPCHECK_ALLOWED_APP_IDS",
        "1:936855916350:android:faef1568ffc100c3a4a66f",
    )
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "1")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "0")
    return _mint_appcheck_token(priv, kid="kid-updates")


def test_updates_endpoints_require_appcheck_when_enabled(monkeypatch):
    updates.reset_update_caches()
    token = _configure_appcheck_env(monkeypatch)
    monkeypatch.setenv("GITHUB_RELEASE_TOKEN", "ghp_secret_pat_value")

    def handler(method, url, headers, kwargs):
        req = httpx.Request(method, url)
        if url.endswith("/releases/latest"):
            return httpx.Response(200, json=_sample_release_json(), headers={"ETag": '"v54"'}, request=req)
        if url.endswith("/releases/assets/9002"):
            return httpx.Response(
                302,
                headers={"Location": "https://objects.githubusercontent.com/signed-manifest?sig=abc"},
                request=req,
            )
        if url.startswith("https://objects.githubusercontent.com/signed-manifest"):
            assert "Authorization" not in headers
            return httpx.Response(200, json=_sample_manifest_json(), request=req)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: _FakeGitHubClient(handler))
    client = TestClient(api.app)

    assert client.get("/updates/laterbox/latest").status_code == 401
    assert client.get("/updates/laterbox/assets/9001/download-url").status_code == 401

    ok = client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": token})
    assert ok.status_code == 200
    assert ok.json()["version"] == "1.0.54"


def test_missing_github_credentials_fails_closed_as_auth_error(monkeypatch):
    updates.reset_update_caches()
    token = _configure_appcheck_env(monkeypatch)
    for var in (
        "GITHUB_APP_ID",
        "GITHUB_APP_INSTALLATION_ID",
        "GITHUB_APP_PRIVATE_KEY",
        "GITHUB_RELEASE_TOKEN",
        "LATERBOX_GITHUB_TOKEN",
        "LATERBOX_ALLOW_UNAUTHENTICATED_GITHUB",
    ):
        monkeypatch.delenv(var, raising=False)

    client = TestClient(api.app)
    resp = client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": token})
    assert resp.status_code == 503
    assert resp.json()["detail"]["code"] == "github_auth_failed"


def test_private_repo_pat_release_and_asset_download_never_leak_token(monkeypatch):
    updates.reset_update_caches()
    token = _configure_appcheck_env(monkeypatch)
    pat = "github_pat_super_secret_readonly_token_12345"
    monkeypatch.setenv("GITHUB_RELEASE_TOKEN", pat)

    recorded_calls = []

    def handler(method, url, headers, kwargs):
        recorded_calls.append((method, url, dict(headers)))
        req = httpx.Request(method, url)
        if url.endswith("/releases/latest"):
            assert headers.get("Authorization") == f"Bearer {pat}"
            return httpx.Response(200, json=_sample_release_json(), headers={"ETag": '"etag-54"'}, request=req)
        if url.endswith("/releases/assets/9002"):
            assert headers.get("Authorization") == f"Bearer {pat}"
            assert headers.get("Accept") == "application/octet-stream"
            return httpx.Response(
                302,
                headers={"Location": "https://objects.githubusercontent.com/github-production-release-asset/manifest?token=temp"},
                request=req,
            )
        if url.startswith("https://objects.githubusercontent.com/github-production-release-asset/manifest"):
            assert "Authorization" not in headers
            return httpx.Response(200, json=_sample_manifest_json(), request=req)
        if url.endswith("/releases/assets/9001"):
            assert headers.get("Authorization") == f"Bearer {pat}"
            assert headers.get("Accept") == "application/octet-stream"
            return httpx.Response(
                302,
                headers={"Location": "https://objects.githubusercontent.com/github-production-release-asset/apk?X-Amz-Signature=deadbeef"},
                request=req,
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: _FakeGitHubClient(handler))
    client = TestClient(api.app)

    rel = client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": token})
    assert rel.status_code == 200
    body = rel.json()
    assert body["tag_name"] == "v1.0.54"
    assert body["delta_manifest"]["targetVersion"] == "1.0.54"
    assert body["assets"][0]["download_path"] == "/updates/laterbox/assets/9001/download-url"
    assert pat not in json.dumps(body)

    dl = client.get("/updates/laterbox/assets/9001/download-url", headers={"X-Firebase-AppCheck": token})
    assert dl.status_code == 200
    dl_body = dl.json()
    assert dl_body["download_url"] == "https://objects.githubusercontent.com/github-production-release-asset/apk?X-Amz-Signature=deadbeef"
    assert dl_body["supports_range"] is True
    assert "no-store" in dl.headers.get("cache-control", "")
    assert pat not in json.dumps(dl_body)


def test_public_repo_unauthenticated_opt_in(monkeypatch):
    updates.reset_update_caches()
    token = _configure_appcheck_env(monkeypatch)
    monkeypatch.delenv("GITHUB_RELEASE_TOKEN", raising=False)
    monkeypatch.setenv("LATERBOX_ALLOW_UNAUTHENTICATED_GITHUB", "1")

    def handler(method, url, headers, kwargs):
        req = httpx.Request(method, url)
        assert "Authorization" not in headers
        if url.endswith("/releases/latest"):
            return httpx.Response(200, json=_sample_release_json(manifest_asset_id=9002), request=req)
        if url.endswith("/releases/assets/9002"):
            return httpx.Response(
                302,
                headers={"Location": "https://objects.githubusercontent.com/pub-manifest"},
                request=req,
            )
        if url.startswith("https://objects.githubusercontent.com/pub-manifest"):
            return httpx.Response(200, json=_sample_manifest_json(), request=req)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: _FakeGitHubClient(handler))
    client = TestClient(api.app)

    resp = client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": token})
    assert resp.status_code == 200
    assert resp.json()["version"] == "1.0.54"


def test_github_app_jwt_exchange_caching_and_401_refresh(monkeypatch):
    updates.reset_update_caches()
    token = _configure_appcheck_env(monkeypatch)
    priv_key, pem = _generate_pem_keypair()
    monkeypatch.delenv("GITHUB_RELEASE_TOKEN", raising=False)
    monkeypatch.setenv("GITHUB_APP_ID", "98765")
    monkeypatch.setenv("GITHUB_APP_INSTALLATION_ID", "445566")
    # Also verify escaped newline PEM handling common in Vercel env vars
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY", pem.replace("\n", "\\n"))

    exchange_count = {"n": 0}
    release_calls = {"n": 0}

    def handler(method, url, headers, kwargs):
        req = httpx.Request(method, url)
        if url == "https://api.github.com/app/installations/445566/access_tokens":
            exchange_count["n"] += 1
            bearer = headers["Authorization"].removeprefix("Bearer ")
            decoded = jwt.decode(bearer, priv_key.public_key(), algorithms=["RS256"])
            assert decoded["iss"] == "98765"
            return httpx.Response(
                201,
                json={
                    "token": f"ghs_inst_{exchange_count['n']}",
                    "expires_at": "2099-01-01T00:00:00Z",
                },
                request=req,
            )
        if url.endswith("/releases/latest"):
            release_calls["n"] += 1
            # Simulate first minted installation token returning 401 -> force refresh once
            if headers.get("Authorization") == "Bearer ghs_inst_1":
                return httpx.Response(401, json={"message": "Bad credentials"}, request=req)
            assert headers.get("Authorization") == "Bearer ghs_inst_2"
            return httpx.Response(200, json=_sample_release_json(), request=req)
        if url.endswith("/releases/assets/9002"):
            assert headers.get("Authorization") == "Bearer ghs_inst_2"
            return httpx.Response(302, headers={"Location": "https://objects.githubusercontent.com/m"}, request=req)
        if url.endswith("/releases/assets/9001"):
            assert headers.get("Authorization") == "Bearer ghs_inst_2"
            return httpx.Response(302, headers={"Location": "https://objects.githubusercontent.com/apk"}, request=req)
        if url == "https://objects.githubusercontent.com/m":
            return httpx.Response(200, json=_sample_manifest_json(), request=req)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: _FakeGitHubClient(handler))
    client = TestClient(api.app)

    resp = client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": token})
    assert resp.status_code == 200
    assert exchange_count["n"] == 2
    assert resp.json()["version"] == "1.0.54"

    # Subsequent asset download reuses cached ghs_inst_2 without minting another App token
    asset = client.get("/updates/laterbox/assets/9001/download-url", headers={"X-Firebase-AppCheck": token})
    assert asset.status_code == 200
    assert asset.json()["download_url"] == "https://objects.githubusercontent.com/apk"
    assert exchange_count["n"] == 2


def test_private_repo_404_without_permission_returns_auth_error_not_no_release(monkeypatch):
    updates.reset_update_caches()
    token = _configure_appcheck_env(monkeypatch)
    monkeypatch.setenv("GITHUB_RELEASE_TOKEN", "bad-or-unscoped-pat")

    def handler(method, url, headers, kwargs):
        req = httpx.Request(method, url)
        if url.endswith("/releases/latest"):
            return httpx.Response(404, json={"message": "Not Found"}, request=req)
        if url.endswith("/releases?per_page=1"):
            return httpx.Response(404, json={"message": "Not Found"}, request=req)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: _FakeGitHubClient(handler))
    client = TestClient(api.app)

    resp = client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": token})
    assert resp.status_code == 502
    assert resp.json()["detail"]["code"] == "github_auth_failed"


def test_accessible_repo_with_no_releases_returns_404_release_not_found(monkeypatch):
    updates.reset_update_caches()
    token = _configure_appcheck_env(monkeypatch)
    monkeypatch.setenv("GITHUB_RELEASE_TOKEN", "valid-pat")

    def handler(method, url, headers, kwargs):
        req = httpx.Request(method, url)
        if url.endswith("/releases/latest"):
            return httpx.Response(404, json={"message": "Not Found"}, request=req)
        if url.endswith("/releases?per_page=1"):
            return httpx.Response(200, json=[], request=req)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: _FakeGitHubClient(handler))
    client = TestClient(api.app)

    resp = client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": token})
    assert resp.status_code == 404
    assert resp.json()["detail"]["code"] == "release_not_found"


def test_etag_revalidation_cache_hit_new_release_invalidation_and_webhook(monkeypatch):
    updates.reset_update_caches()
    token = _configure_appcheck_env(monkeypatch)
    monkeypatch.setenv("GITHUB_RELEASE_TOKEN", "valid-pat")
    monkeypatch.setenv("LATERBOX_RELEASE_CACHE_TTL_SEC", "300")
    monkeypatch.setenv("LATERBOX_RELEASE_MANUAL_REFRESH_COOLDOWN_SEC", "0")
    monkeypatch.setenv("LATERBOX_GITHUB_WEBHOOK_SECRET", "hook-secret-123")

    state = {"tag": "v1.0.54", "etag": '"etag-54"', "return_304": False, "upstream_latest_calls": 0}

    def handler(method, url, headers, kwargs):
        req = httpx.Request(method, url)
        if url.endswith("/releases/latest"):
            state["upstream_latest_calls"] += 1
            if state["return_304"] and headers.get("If-None-Match") == state["etag"]:
                return httpx.Response(304, headers={"ETag": state["etag"]}, request=req)
            return httpx.Response(
                200,
                json=_sample_release_json(tag=state["tag"], asset_id=9100 if state["tag"] == "v1.0.55" else 9001, manifest_asset_id=9102 if state["tag"] == "v1.0.55" else 9002),
                headers={"ETag": state["etag"]},
                request=req,
            )
        if "/releases/assets/9002" in url or "/releases/assets/9102" in url:
            return httpx.Response(302, headers={"Location": f"https://objects.githubusercontent.com/manifest-{state['tag']}"}, request=req)
        if url.startswith("https://objects.githubusercontent.com/manifest-"):
            ver = state["tag"].lstrip("v")
            return httpx.Response(200, json=_sample_manifest_json(version=ver), request=req)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: _FakeGitHubClient(handler))
    client = TestClient(api.app)

    # 1. Cold cache miss
    r1 = client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": token})
    assert r1.status_code == 200
    assert r1.json()["cache"]["status"] == "miss"
    assert state["upstream_latest_calls"] == 1

    # 2. Warm cache hit (zero upstream calls)
    r2 = client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": token})
    assert r2.status_code == 200
    assert r2.json()["cache"]["status"] == "hit"
    assert state["upstream_latest_calls"] == 1

    # 3. Conditional ETag revalidation (304 Not Modified)
    state["return_304"] = True
    r3 = client.get("/updates/laterbox/latest?refresh=1", headers={"X-Firebase-AppCheck": token})
    assert r3.status_code == 200
    assert r3.json()["cache"]["status"] == "revalidated"
    assert state["upstream_latest_calls"] == 2

    # 4. New release published -> ETag mismatch returns 200 and updates cache cleanly
    state["return_304"] = False
    state["tag"] = "v1.0.55"
    state["etag"] = '"etag-55"'
    r4 = client.get("/updates/laterbox/latest?refresh=1", headers={"X-Firebase-AppCheck": token})
    assert r4.status_code == 200
    assert r4.json()["version"] == "1.0.55"
    assert r4.json()["cache"]["status"] == "miss"

    # 5. Webhook cache invalidation with HMAC-SHA256
    payload = b'{"action":"published"}'
    sig = "sha256=" + hmac.new(b"hook-secret-123", payload, hashlib.sha256).hexdigest()
    bad_inv = client.post("/updates/laterbox/cache/invalidate", content=payload, headers={"X-Hub-Signature-256": "sha256=bad"})
    assert bad_inv.status_code == 401
    ok_inv = client.post("/updates/laterbox/cache/invalidate", content=payload, headers={"X-Hub-Signature-256": sig})
    assert ok_inv.status_code == 200

    r5 = client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": token})
    assert r5.status_code == 200
    assert r5.json()["cache"]["status"] == "miss"


def test_rate_limit_serves_stale_cache_when_warm_and_returns_429_when_cold(monkeypatch):
    updates.reset_update_caches()
    token = _configure_appcheck_env(monkeypatch)
    monkeypatch.setenv("GITHUB_RELEASE_TOKEN", "valid-pat")
    monkeypatch.setenv("LATERBOX_RELEASE_MANUAL_REFRESH_COOLDOWN_SEC", "0")

    mode = {"rate_limited": True}

    def handler(method, url, headers, kwargs):
        req = httpx.Request(method, url)
        if url.endswith("/releases/latest"):
            if mode["rate_limited"]:
                return httpx.Response(
                    403,
                    headers={"X-RateLimit-Remaining": "0", "Retry-After": "45"},
                    json={"message": "API rate limit exceeded"},
                    request=req,
                )
            return httpx.Response(200, json=_sample_release_json(), headers={"ETag": '"e1"'}, request=req)
        if url.endswith("/releases/assets/9002"):
            return httpx.Response(302, headers={"Location": "https://objects.githubusercontent.com/m"}, request=req)
        if url == "https://objects.githubusercontent.com/m":
            return httpx.Response(200, json=_sample_manifest_json(), request=req)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: _FakeGitHubClient(handler))
    client = TestClient(api.app)

    # Cold cache + rate limit -> 429 with Retry-After and github_rate_limited
    cold = client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": token})
    assert cold.status_code == 429
    assert cold.headers.get("retry-after") == "45"
    assert cold.json()["detail"]["code"] == "github_rate_limited"
    assert cold.json()["detail"]["retry_after_seconds"] == 45

    # Warm cache first, then simulate rate limit -> serves stale cache gracefully
    updates.reset_update_caches()
    mode["rate_limited"] = False
    warm = client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": token})
    assert warm.status_code == 200

    mode["rate_limited"] = True
    stale = client.get("/updates/laterbox/latest?refresh=1", headers={"X-Firebase-AppCheck": token})
    assert stale.status_code == 200
    assert stale.json()["cache"]["status"] == "stale"
    assert stale.headers.get("x-laterbox-cache") == "stale"


def test_single_flight_deduplicates_concurrent_release_checks(monkeypatch):
    updates.reset_update_caches()
    token = _configure_appcheck_env(monkeypatch)
    monkeypatch.setenv("GITHUB_RELEASE_TOKEN", "valid-pat")

    counter_lock = threading.Lock()
    upstream_calls = {"n": 0}

    def handler(method, url, headers, kwargs):
        req = httpx.Request(method, url)
        if url.endswith("/releases/latest"):
            time.sleep(0.08)
            with counter_lock:
                upstream_calls["n"] += 1
            return httpx.Response(200, json=_sample_release_json(), headers={"ETag": '"sf"'}, request=req)
        if url.endswith("/releases/assets/9002"):
            return httpx.Response(302, headers={"Location": "https://objects.githubusercontent.com/sf-m"}, request=req)
        if url == "https://objects.githubusercontent.com/sf-m":
            return httpx.Response(200, json=_sample_manifest_json(), request=req)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: _FakeGitHubClient(handler))
    client = TestClient(api.app)

    def _call():
        return client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": token})

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(pool.map(lambda _: _call(), range(8)))

    assert all(r.status_code == 200 for r in responses)
    assert upstream_calls["n"] == 1


def test_unexpected_asset_redirect_host_is_rejected(monkeypatch):
    updates.reset_update_caches()
    token = _configure_appcheck_env(monkeypatch)
    monkeypatch.setenv("GITHUB_RELEASE_TOKEN", "valid-pat")

    def handler(method, url, headers, kwargs):
        req = httpx.Request(method, url)
        return httpx.Response(302, headers={"Location": "https://evil.example.com/payload.apk"}, request=req)

    monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: _FakeGitHubClient(handler))
    client = TestClient(api.app)

    resp = client.get("/updates/laterbox/assets/9001/download-url", headers={"X-Firebase-AppCheck": token})
    assert resp.status_code == 502
    assert resp.json()["detail"]["code"] == "github_upstream_error"


def _make_stateless_ghs_token(seed: str = "1") -> str:
    header = "ghs_" + ("eyJhbGciOiJFUzI1NiIsInR5cCI6IkpXVCJ9")
    payload = "eyJpc3MiOiJnaXRodWIiLCJzdWIiOiJpbnN0YWxsYXRpb246MTgzNDA1MTU4IiwiaWF0IjoxNzk1MDI2MDAwLCJleHAiOjE3OTUwMjk2MDAsInBlcm1pc3Npb25zIjp7ImNvbnRlbnRzIjoicmVhZCIsIm1ldGFkYXRhIjoicmVhZCJ9fQ"
    sig_pad = (seed * 300)[: 520 - len(header) - len(payload) - 2]
    token = f"{header}.{payload}.{sig_pad}"
    assert 510 <= len(token) <= 530
    return token


def test_installation_token_supports_both_legacy_and_stateless_formats(monkeypatch):
    legacy_token = "ghs_legacy40charInstallationToken0123456"
    assert len(legacy_token) == 40
    stateless_token = _make_stateless_ghs_token("AbCdEf0123456789")
    assert len(stateless_token) == 520

    for issued_token in (legacy_token, stateless_token):
        updates.reset_update_caches()
        appcheck = _configure_appcheck_env(monkeypatch)
        priv_key, pem = _generate_pem_keypair()
        monkeypatch.delenv("GITHUB_RELEASE_TOKEN", raising=False)
        monkeypatch.setenv("GITHUB_APP_ID", "5820691")
        monkeypatch.setenv("GITHUB_APP_INSTALLATION_ID", "183405158")
        monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY", pem)

        exchange_count = {"n": 0}
        seen_bearer_tokens = []

        def handler(method, url, headers, kwargs):
            req = httpx.Request(method, url)
            assert "X-GitHub-Stateless-S2S-Token" not in headers
            if url == "https://api.github.com/app/installations/183405158/access_tokens":
                exchange_count["n"] += 1
                app_jwt = headers["Authorization"].removeprefix("Bearer ")
                decoded = jwt.decode(app_jwt, priv_key.public_key(), algorithms=["RS256"])
                assert decoded["iss"] == "5820691"
                return httpx.Response(
                    201,
                    json={
                        "token": issued_token,
                        "expires_at": "2099-01-01T00:00:00Z",
                    },
                    request=req,
                )
            if url.endswith("/releases/latest"):
                seen_bearer_tokens.append(headers.get("Authorization"))
                assert headers.get("Authorization") == f"Bearer {issued_token}"
                return httpx.Response(200, json=_sample_release_json(), headers={"ETag": '"v54"'}, request=req)
            if url.endswith("/releases/assets/9002"):
                seen_bearer_tokens.append(headers.get("Authorization"))
                assert headers.get("Authorization") == f"Bearer {issued_token}"
                return httpx.Response(302, headers={"Location": "https://objects.githubusercontent.com/manifest-54"}, request=req)
            if url.endswith("/releases/assets/9001"):
                seen_bearer_tokens.append(headers.get("Authorization"))
                assert headers.get("Authorization") == f"Bearer {issued_token}"
                return httpx.Response(302, headers={"Location": "https://objects.githubusercontent.com/apk-54"}, request=req)
            if url == "https://objects.githubusercontent.com/manifest-54":
                assert "Authorization" not in headers
                return httpx.Response(200, json=_sample_manifest_json(), request=req)
            raise AssertionError(f"Unexpected URL: {url}")

        monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: _FakeGitHubClient(handler))
        client = TestClient(api.app)

        rel = client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": appcheck})
        assert rel.status_code == 200
        rel_body = rel.json()
        assert rel_body["version"] == "1.0.54"
        assert rel_body["delta_manifest"]["targetVersion"] == "1.0.54"
        assert issued_token not in json.dumps(rel_body)

        dl = client.get("/updates/laterbox/assets/9001/download-url", headers={"X-Firebase-AppCheck": appcheck})
        assert dl.status_code == 200
        dl_body = dl.json()
        assert dl_body["download_url"] == "https://objects.githubusercontent.com/apk-54"
        assert issued_token not in json.dumps(dl_body)

        # Release metadata + manifest asset + APK asset all reused the single cached installation token
        assert exchange_count["n"] == 1
        assert seen_bearer_tokens == [f"Bearer {issued_token}"] * 3


def test_stateless_and_legacy_token_expiration_triggers_fresh_exchange(monkeypatch):
    from datetime import datetime, timezone

    legacy_token = "ghs_legacy40charInstallationToken0123456"
    stateless_token_1 = _make_stateless_ghs_token("FirstTokenSeed")
    stateless_token_2 = _make_stateless_ghs_token("SecondTokenSeed")

    for near_expiry_tok, refreshed_tok in (
        (legacy_token, stateless_token_1),
        (stateless_token_1, stateless_token_2),
    ):
        updates.reset_update_caches()
        appcheck = _configure_appcheck_env(monkeypatch)
        _, pem = _generate_pem_keypair()
        monkeypatch.delenv("GITHUB_RELEASE_TOKEN", raising=False)
        monkeypatch.setenv("GITHUB_APP_ID", "5820691")
        monkeypatch.setenv("GITHUB_APP_INSTALLATION_ID", "183405158")
        monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY", pem)
        monkeypatch.setenv("LATERBOX_RELEASE_MANUAL_REFRESH_COOLDOWN_SEC", "0")

        base_now = time.time()
        first_exp_iso = datetime.fromtimestamp(base_now + 600, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        second_exp_iso = datetime.fromtimestamp(base_now + 3600, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        minted = []

        def handler(method, url, headers, kwargs):
            req = httpx.Request(method, url)
            if url == "https://api.github.com/app/installations/183405158/access_tokens":
                if not minted:
                    minted.append(near_expiry_tok)
                    return httpx.Response(
                        201,
                        json={"token": near_expiry_tok, "expires_at": first_exp_iso},
                        request=req,
                    )
                minted.append(refreshed_tok)
                return httpx.Response(
                    201,
                    json={"token": refreshed_tok, "expires_at": second_exp_iso},
                    request=req,
                )
            if url.endswith("/releases/latest"):
                expected = minted[-1]
                assert headers.get("Authorization") == f"Bearer {expected}"
                return httpx.Response(200, json=_sample_release_json(), headers={"ETag": '"e1"'}, request=req)
            if url.endswith("/releases/assets/9002"):
                expected = minted[-1]
                assert headers.get("Authorization") == f"Bearer {expected}"
                return httpx.Response(302, headers={"Location": "https://objects.githubusercontent.com/m"}, request=req)
            if url.endswith("/releases/assets/9001"):
                expected = minted[-1]
                assert headers.get("Authorization") == f"Bearer {expected}"
                return httpx.Response(302, headers={"Location": "https://objects.githubusercontent.com/apk"}, request=req)
            if url == "https://objects.githubusercontent.com/m":
                return httpx.Response(200, json=_sample_manifest_json(), request=req)
            raise AssertionError(f"Unexpected URL: {url}")

        monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: _FakeGitHubClient(handler))
        client = TestClient(api.app)

        # While >300s remains on token, both /releases/latest and manifest resolution reuse near_expiry_tok
        r1 = client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": appcheck})
        assert r1.status_code == 200
        assert minted == [near_expiry_tok]

        # Simulate entering the 300s proactive refresh window (~200s remaining)
        with updates._state_lock:
            updates._installation_token_cache["expires_at_epoch"] = time.time() + 200.0

        r2 = client.get("/updates/laterbox/assets/9001/download-url", headers={"X-Firebase-AppCheck": appcheck})
        assert r2.status_code == 200
        assert minted == [near_expiry_tok, refreshed_tok]


def test_rolling_manifest_serialization_and_updated_at_refresh_invalidation(monkeypatch):
    updates.reset_update_caches()
    appcheck = _configure_appcheck_env(monkeypatch)
    monkeypatch.setenv("GITHUB_RELEASE_TOKEN", "valid-pat")
    monkeypatch.setenv("LATERBOX_RELEASE_CACHE_TTL_SEC", "300")
    monkeypatch.setenv("LATERBOX_RELEASE_MANUAL_REFRESH_COOLDOWN_SEC", "0")

    patches = []
    release_assets = [
        {"id": 9501, "name": "Laterbox-ARM64.apk", "size": 61658218, "content_type": "application/vnd.android.package-archive"},
        {"id": 9502, "name": "Laterbox-ARM32.apk", "size": 55004494, "content_type": "application/vnd.android.package-archive"},
        {"id": 9503, "name": "Laterbox-Universal.apk", "size": 105159854, "content_type": "application/vnd.android.package-archive"},
        {"id": 9599, "name": "delta-manifest.json", "size": 4096, "content_type": "application/json", "updated_at": "2026-11-18T23:45:54Z"},
    ]
    aid = 9600
    for minor in range(50, 55):
        ver = f"1.0.{minor}"
        for label, arch, apk_name in (
            ("ARM32", "armeabi-v7a", "Laterbox-ARM32.apk"),
            ("ARM64", "arm64-v8a", "Laterbox-ARM64.apk"),
            ("Universal", "universal", "Laterbox-Universal.apk"),
        ):
            aid += 1
            patch_filename = f"Laterbox-{label}-{ver}-to-1.0.55.patch"
            release_assets.append(
                {"id": aid, "name": patch_filename, "size": 4000000 + minor, "content_type": "application/octet-stream"}
            )
            patches.append(
                {
                    "architecture": arch,
                    "baseArchitecture": arch,
                    "architectureLabel": label,
                    "baseVersion": ver,
                    "baseVersionCode": 160 + minor,
                    "baseApkSha256": f"{minor}" * 32,
                    "targetApkFilename": apk_name,
                    "targetApkSha256": "b" * 64,
                    "targetApkSize": 60000000,
                    "patchFilename": patch_filename,
                    "patchSha256": "c" * 64,
                    "patchSize": 4000000 + minor,
                    "patchAlgorithm": "BSDIFF40",
                }
            )

    state = {
        "updated_at": "2026-11-18T23:45:54Z",
        "etag": '"etag-55-v1"',
        "manifest_version": 1,
        "manifest_fetch_count": 0,
    }

    def handler(method, url, headers, kwargs):
        req = httpx.Request(method, url)
        if url.endswith("/releases/latest"):
            assets = [dict(a) for a in release_assets]
            for a in assets:
                if a["id"] == 9599:
                    a["updated_at"] = state["updated_at"]
            return httpx.Response(
                200,
                json={
                    "id": 555055,
                    "tag_name": "v1.0.55",
                    "name": "Laterbox v1.0.55",
                    "body": "Release 1.0.55",
                    "html_url": "https://github.com/Adetisola/Laterbox/releases/tag/v1.0.55",
                    "published_at": "2026-11-18T23:45:54Z",
                    "draft": False,
                    "prerelease": False,
                    "assets": assets,
                },
                headers={"ETag": state["etag"]},
                request=req,
            )
        if url.endswith("/releases/assets/9599"):
            return httpx.Response(302, headers={"Location": "https://objects.githubusercontent.com/m55"}, request=req)
        if url == "https://objects.githubusercontent.com/m55":
            state["manifest_fetch_count"] += 1
            active_patches = patches[-3:] if state["manifest_version"] == 1 else patches
            return httpx.Response(
                200,
                json={
                    "schemaVersion": 1,
                    "targetVersion": "1.0.55",
                    "targetVersionCode": 168,
                    "generatedAt": 1795045554000 + state["manifest_fetch_count"],
                    "patches": active_patches,
                },
                request=req,
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: _FakeGitHubClient(handler))
    client = TestClient(api.app)

    r1 = client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": appcheck})
    assert r1.status_code == 200
    body1 = r1.json()
    assert len(body1["delta_manifest"]["patches"]) == 3
    assert state["manifest_fetch_count"] == 1

    # Simulate replacing delta-manifest.json on the same asset id (new updated_at & ETag) + ?refresh=1
    state["updated_at"] = "2026-11-19T00:30:00Z"
    state["etag"] = '"etag-55-v2"'
    state["manifest_version"] = 2

    r2 = client.get("/updates/laterbox/latest?refresh=1", headers={"X-Firebase-AppCheck": appcheck})
    assert r2.status_code == 200
    body2 = r2.json()
    assert state["manifest_fetch_count"] == 2
    assert len(body2["delta_manifest"]["patches"]) == 15
    base_versions = {p["baseVersion"] for p in body2["delta_manifest"]["patches"]}
    assert base_versions == {"1.0.50", "1.0.51", "1.0.52", "1.0.53", "1.0.54"}
    assert "GITHUB_RELEASE_TOKEN" not in json.dumps(body2)
    assert "valid-pat" not in json.dumps(body2)


def test_distribution_cutover_rotates_asset_ids_and_clears_stale_cache(monkeypatch):
    """
    Simulates migrating Adetisola/Laterbox from the legacy source repository to a
    newly created artifact-only distribution repository where every release asset receives
    new GitHub asset IDs and sanitized release notes.
    """
    updates.reset_update_caches()
    appcheck = _configure_appcheck_env(monkeypatch)
    monkeypatch.setenv("LATERBOX_GITHUB_REPO", "Adetisola/Laterbox")
    monkeypatch.setenv("LATERBOX_ALLOW_UNAUTHENTICATED_GITHUB", "1")
    monkeypatch.setenv("MOVIEBOX_ADMIN_TOKEN", "cutover-admin-secret")
    for var in ("GITHUB_APP_ID", "GITHUB_APP_INSTALLATION_ID", "GITHUB_APP_PRIVATE_KEY", "GITHUB_RELEASE_TOKEN"):
        monkeypatch.delenv(var, raising=False)

    phase = {"cutover": False}

    def handler(method, url, headers, kwargs):
        req = httpx.Request(method, url)
        if url.endswith("/repos/Adetisola/Laterbox/releases/latest"):
            if not phase["cutover"]:
                return httpx.Response(
                    200,
                    json=_sample_release_json(tag="v1.0.61", asset_id=11001, manifest_asset_id=11002),
                    headers={"ETag": '"old-repo-v61"'},
                    request=req,
                )
            return httpx.Response(
                200,
                json=_sample_release_json(tag="v1.0.61", asset_id=88001, manifest_asset_id=88002),
                headers={"ETag": '"new-dist-v61"'},
                request=req,
            )
        if url.endswith("/releases/assets/11002"):
            return httpx.Response(302, headers={"Location": "https://objects.githubusercontent.com/old-m61"}, request=req)
        if url.endswith("/releases/assets/88002"):
            return httpx.Response(302, headers={"Location": "https://objects.githubusercontent.com/new-m61"}, request=req)
        if url == "https://objects.githubusercontent.com/old-m61":
            return httpx.Response(200, json=_sample_manifest_json("1.0.61"), request=req)
        if url == "https://objects.githubusercontent.com/new-m61":
            return httpx.Response(200, json=_sample_manifest_json("1.0.61"), request=req)
        if url.endswith("/releases/assets/88001"):
            return httpx.Response(302, headers={"Location": "https://objects.githubusercontent.com/new-apk-61"}, request=req)
        if url.endswith("/releases/assets/11001"):
            return httpx.Response(404, json={"message": "Not Found"}, request=req)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: _FakeGitHubClient(handler))
    client = TestClient(api.app)

    before = client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": appcheck})
    assert before.status_code == 200
    assert before.json()["assets"][0]["id"] == 11001

    # Perform simulated repository cutover and invalidate stale cache
    phase["cutover"] = True
    inv = client.post(
        "/updates/laterbox/cache/invalidate",
        headers={"Authorization": "Bearer cutover-admin-secret"},
    )
    assert inv.status_code == 200

    after = client.get("/updates/laterbox/latest", headers={"X-Firebase-AppCheck": appcheck})
    assert after.status_code == 200
    asset_ids = {a["name"]: a["id"] for a in after.json()["assets"]}
    assert asset_ids["Laterbox-ARM64.apk"] == 88001
    assert asset_ids["delta-manifest.json"] == 88002

    dl = client.get("/updates/laterbox/assets/88001/download-url", headers={"X-Firebase-AppCheck": appcheck})
    assert dl.status_code == 200
    assert dl.json()["download_url"] == "https://objects.githubusercontent.com/new-apk-61"


def test_admin_release_catalogue_resolves_real_version_codes_without_guessing(monkeypatch):
    from config import auth as config_auth
    from config.models import AdminPrincipal

    updates.reset_update_caches()
    config_auth.reset_auth_state()
    monkeypatch.setenv("LATERBOX_GITHUB_REPO", "Adetisola/Laterbox")
    monkeypatch.setenv("LATERBOX_ALLOW_UNAUTHENTICATED_GITHUB", "1")

    calls = {"list": 0, "manifest": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url.endswith("/repos/Adetisola/Laterbox/releases?per_page=100"):
            calls["list"] += 1
            return httpx.Response(
                200,
                json=[
                    {
                        "tag_name": "v1.0.65",
                        "published_at": "2026-11-22T12:48:53Z",
                        "html_url": "https://github.com/Adetisola/Laterbox/releases/tag/v1.0.65",
                        "draft": False,
                        "prerelease": False,
                        "assets": [{"id": 9101, "name": "delta-manifest.json"}],
                    },
                    {
                        "tag_name": "v1.0.34",
                        "published_at": "2026-11-21T10:41:41Z",
                        "html_url": "https://github.com/Adetisola/Laterbox/releases/tag/v1.0.34",
                        "draft": False,
                        "prerelease": False,
                        "assets": [{"id": 9034, "name": "Laterbox-Universal.apk"}],
                    },
                ],
                request=req,
            )
        if url.endswith("/repos/Adetisola/Laterbox/releases/assets/9101"):
            return httpx.Response(302, headers={"Location": "https://objects.githubusercontent.com/dm-65"}, request=req)
        if url == "https://objects.githubusercontent.com/dm-65":
            calls["manifest"] += 1
            return httpx.Response(200, json={"targetVersion": "1.0.65", "targetVersionCode": 198}, request=req)
        raise AssertionError(f"Unexpected URL: {url}")

    class _FakeGitHubClient:
        def __init__(self, fn):
            self._fn = fn
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def request(self, method, url, headers=None):
            return self._fn(httpx.Request(method, url, headers=headers))
        def get(self, url, headers=None):
            return self._fn(httpx.Request("GET", url, headers=headers))

    monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: _FakeGitHubClient(handler))
    client = TestClient(api.app)

    # Unauthenticated blocked
    assert client.get("/config/v1/admin/releases").status_code == 401

    monkeypatch.setattr(
        config_auth,
        "verify_firebase_admin_session_cookie",
        lambda c: AdminPrincipal(uid="admin-1", email="ops@laterbox.app", claims={"admin": True}),
    )
    res1 = client.get("/config/v1/admin/releases", headers={"X-Firebase-Session": "admin-cookie"})
    assert res1.status_code == 200
    body = res1.json()
    assert body["latest"]["tagName"] == "v1.0.65"
    assert body["latest"]["versionCode"] == 198
    assert body["latest"]["supportsRemoteConfig"] is True
    assert body["releases"][1]["tagName"] == "v1.0.34"
    assert body["releases"][1]["versionCode"] == 146
    assert body["releases"][1]["supportsRemoteConfig"] is False

    # Cached hit does not re-hit GitHub
    res2 = client.get("/config/v1/admin/releases", headers={"X-Firebase-Session": "admin-cookie"})
    assert res2.status_code == 200
    assert res2.json()["cache"]["status"] == "hit"
    assert calls["list"] == 1


def test_updates_latest_supports_specific_tag_query(monkeypatch):
    updates.reset_update_caches()
    monkeypatch.setenv("LATERBOX_GITHUB_REPO", "Adetisola/Laterbox")
    monkeypatch.setenv("LATERBOX_ALLOW_UNAUTHENTICATED_GITHUB", "1")
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "0")

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url.endswith("/repos/Adetisola/Laterbox/releases/tags/v1.0.65"):
            return httpx.Response(
                200,
                json={
                    "id": 6501,
                    "tag_name": "v1.0.65",
                    "name": "Laterbox v1.0.65",
                    "body": "Release 65 notes",
                    "html_url": "https://github.com/Adetisola/Laterbox/releases/tag/v1.0.65",
                    "assets": [{"id": 65001, "name": "Laterbox-v1.0.65-universal.apk", "size": 25000000}],
                },
                request=req,
            )
        if url.endswith("/repos/Adetisola/Laterbox/releases/tags/v9.9.9"):
            return httpx.Response(404, json={"message": "Not Found"}, request=req)
        raise AssertionError(f"Unexpected URL: {url}")

    class _FakeGitHubClient:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def request(self, method, url, headers=None):
            return handler(httpx.Request(method, url, headers=headers))
        def get(self, url, headers=None):
            return self.request("GET", url, headers=headers)

    monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: _FakeGitHubClient())
    client = TestClient(api.app)

    bad = client.get("/updates/laterbox/latest?tag=v1.0.65/../../etc", headers={"X-API-Key": "test-key"})
    assert bad.status_code == 400

    res = client.get("/updates/laterbox/latest?tag=v1.0.65", headers={"X-API-Key": "test-key"})
    assert res.status_code == 200
    assert res.json()["tag_name"] == "v1.0.65"
    assert res.json()["assets"][0]["id"] == 65001

    cached_res = client.get("/updates/laterbox/latest?tag=v1.0.65", headers={"X-API-Key": "test-key"})
    assert cached_res.status_code == 200
    assert cached_res.json()["cache"]["status"] == "hit"

    missing = client.get("/updates/laterbox/latest?tag=v9.9.9", headers={"X-API-Key": "test-key"})
    assert missing.status_code == 404


def test_internal_channel_resolves_staging_prerelease_debug_manifest_and_download_url(monkeypatch):
    updates.reset_update_caches()
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("GITHUB_RELEASE_TOKEN", "valid-pat")

    debug_manifest_payload = {
        "schema_version": 1,
        "channel": "internal",
        "application_id": "com.laterbox.app.debug",
        "version_code": 1015,
        "version_name": "1.0.96-debug.1015",
        "tag_name": "debug-1015-bb67a45",
        "signing_cert_sha256": "6863568751e20eead8576f692b0b891026581ef7fa59ac588a112f013b136756",
    }
    delta_manifest_payload = {
        "schemaVersion": 1,
        "targetVersion": "1.0.96-debug.1015",
        "targetVersionCode": 1015,
        "patches": [],
    }

    def handler(req: httpx.Request):
        url = str(req.url)
        if url.endswith("/repos/Adetisola/Laterbox-Dist-Staging/releases?per_page=10"):
            return httpx.Response(
                200,
                json=[
                    {"id": 1, "tag_name": "draft-1", "draft": True, "prerelease": True, "assets": []},
                    {
                        "id": 2,
                        "tag_name": "debug-1015-bb67a45",
                        "name": "Laterbox Debug 1.0.96-debug.1015",
                        "draft": False,
                        "prerelease": True,
                        "assets": [
                            {"id": 8801, "name": "Laterbox-Debug-ARM64.apk", "size": 63902826},
                            {"id": 8802, "name": "debug-manifest.json", "size": 800, "updated_at": "2026-12-06T14:17:00Z"},
                            {"id": 8803, "name": "delta-manifest.json", "size": 400, "updated_at": "2026-12-06T14:17:00Z"},
                        ],
                    },
                ],
                request=req,
            )
        if url.endswith("/repos/Adetisola/Laterbox-Dist-Staging/releases/assets/8802"):
            return httpx.Response(302, headers={"Location": "https://objects.githubusercontent.com/debug-manifest-1015"}, request=req)
        if url.endswith("/repos/Adetisola/Laterbox-Dist-Staging/releases/assets/8803"):
            return httpx.Response(302, headers={"Location": "https://objects.githubusercontent.com/delta-manifest-1015"}, request=req)
        if url.endswith("/repos/Adetisola/Laterbox-Dist-Staging/releases/assets/8801"):
            return httpx.Response(302, headers={"Location": "https://objects.githubusercontent.com/Laterbox-Debug-ARM64.apk"}, request=req)
        if url == "https://objects.githubusercontent.com/debug-manifest-1015":
            return httpx.Response(200, json=debug_manifest_payload, request=req)
        if url == "https://objects.githubusercontent.com/delta-manifest-1015":
            return httpx.Response(200, json=delta_manifest_payload, request=req)
        raise AssertionError(f"Unexpected URL: {url}")

    class _FakeGitHubClient:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def request(self, method, url, headers=None, **kwargs):
            return handler(httpx.Request(method, url, headers=headers))
        def get(self, url, headers=None, **kwargs):
            return self.request("GET", url, headers=headers)

    monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: _FakeGitHubClient())
    client = TestClient(api.app)

    bad_ch = client.get("/updates/laterbox/latest?channel=beta", headers={"X-API-Key": "test-key"})
    assert bad_ch.status_code == 400

    res = client.get("/updates/laterbox/latest?channel=internal", headers={"X-API-Key": "test-key"})
    assert res.status_code == 200
    body = res.json()
    assert body["repo"] == "Adetisola/Laterbox-Dist-Staging"
    assert body["channel"] == "internal"
    assert body["prerelease"] is True
    assert body["tag_name"] == "debug-1015-bb67a45"
    assert body["debug_manifest"]["version_code"] == 1015
    assert body["delta_manifest"]["targetVersionCode"] == 1015
    assert body["assets"][0]["download_path"] == "/updates/laterbox/assets/8801/download-url?channel=internal"

    dl = client.get("/updates/laterbox/assets/8801/download-url?channel=internal", headers={"X-API-Key": "test-key"})
    assert dl.status_code == 200
    assert dl.json()["download_url"] == "https://objects.githubusercontent.com/Laterbox-Debug-ARM64.apk"

