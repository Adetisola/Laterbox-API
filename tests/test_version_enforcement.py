"""Tests for server-side minimum supported Android version enforcement, monitor mode, allowlists, and release manifest."""

from __future__ import annotations

import hashlib
import hmac as hmac_mod
import secrets as _secrets
import time

import httpx
import pytest

import api
import security
import updates
from analytics.repository import InMemoryAnalyticsRepository, set_analytics_repository_for_testing
from config import auth as config_auth
from config import service as config_service
from config.models import AdminPrincipal, default_config_payload
from config.repository import InMemoryConfigRepository
from security import _canonicalize_query
from tests.test_support import FakeGitHubClient, make_test_client, setup_appcheck_env


def _publish_version_policy(
    *,
    min_code: int,
    min_tag: str = "",
    rec_code: int = 0,
    rec_tag: str = "",
    mode: str = "disabled",
    enforce_flag: bool = False,
    update_message: str = "",
    base_rev: int = 0,
):
    cfg = default_config_payload().model_dump(mode="json")
    cfg["versionPolicy"] = {
        "minimumSupportedVersionCode": min_code,
        "recommendedVersionCode": rec_code,
        "enforcementEnabled": enforce_flag,
        "enforcementMode": mode,
        "minimumSupportedTag": min_tag,
        "recommendedTag": rec_tag,
        "updateMessage": update_message,
    }
    return config_service.publish_draft(
        raw_config=cfg,
        expected_base_revision=base_rev,
        summary=f"Set version policy mode={mode} min={min_code}",
        actor=AdminPrincipal(uid="admin_1", email="admin@laterbox.app"),
    )


def test_version_enforcement_monitor_and_enforce_modes_across_routes(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")
    monkeypatch.setenv("LATERBOX_SHARE_METADATA_KEY", "web-share-secret")
    monkeypatch.setenv("LATERBOX_POLICY_CACHE_TTL_SEC", "0")

    cfg_repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(cfg_repo)
    analytics_repo = InMemoryAnalyticsRepository()
    set_analytics_repository_for_testing(analytics_repo)
    updates.reset_update_caches()
    client = make_test_client(api.app)

    try:
        # 1. Monitor mode observes supported, below_minimum, missing, malformed without blocking
        pub_mon = _publish_version_policy(
            min_code=195,
            min_tag="v1.0.64",
            rec_code=199,
            rec_tag="v1.0.66",
            mode="monitor",
        )
        assert pub_mon.config.versionPolicy.enforcementMode == "monitor"
        assert pub_mon.config.versionPolicy.enforcementEnabled is False

        # Trigger covered Android endpoint (/ai/v1/capabilities/evaluate avoids upstream scraping calls)
        eval_body = {"clientVersionCode": 190, "clientVersionName": "1.0.61"}
        r_old = client.post(
            "/ai/v1/capabilities/evaluate",
            headers={"X-API-Key": "test-key", "X-Laterbox-Client": "android", "X-Laterbox-Version-Code": "194"},
            json=eval_body,
        )
        r_missing = client.post(
            "/ai/v1/capabilities/evaluate",
            headers={"X-API-Key": "test-key"},
            json=eval_body,
        )
        r_bad = client.post(
            "/ai/v1/capabilities/evaluate",
            headers={"X-API-Key": "test-key", "X-Laterbox-Version-Code": "v1.0.64"},
            json=eval_body,
        )
        r_ok = client.post(
            "/ai/v1/capabilities/evaluate",
            headers={"X-API-Key": "test-key", "X-Laterbox-Client": "android", "X-Laterbox-Version-Code": "198"},
            json=eval_body,
        )
        assert r_old.status_code == 200
        assert r_missing.status_code == 200
        assert r_bad.status_code == 200
        assert r_ok.status_code == 200

        api.app.dependency_overrides[config_auth.require_admin_auth] = lambda: AdminPrincipal(
            uid="admin_1", email="admin@laterbox.app", auth_time=0
        )
        ov_mon = client.get("/config/v1/admin/analytics/overview").json()
        assert ov_mon["versionEnforcementSummary"]["mode"] == "monitor"
        assert ov_mon["versionEnforcementSummary"]["belowMinimum"] == 1
        assert ov_mon["versionEnforcementSummary"]["missingVersion"] == 1
        assert ov_mon["versionEnforcementSummary"]["malformedVersion"] == 1
        assert ov_mon["versionEnforcementSummary"]["supported"] == 1
        assert ov_mon["versionEnforcementSummary"]["blocked"] == 0

        # 2. Enforce mode returns HTTP 426 Upgrade Required on below_minimum, missing, and malformed
        pub_enf = _publish_version_policy(
            min_code=195,
            min_tag="v1.0.64",
            rec_code=199,
            rec_tag="v1.0.66",
            mode="enforce",
            update_message="Update to continue using Laterbox.",
            base_rev=pub_mon.revision,
        )
        assert pub_enf.config.versionPolicy.enforcementEnabled is True
        assert pub_enf.config.versionPolicy.enforcementMode == "enforce"

        for bad_headers in [
            {"X-API-Key": "test-key", "X-Laterbox-Version-Code": "194"},
            {"X-API-Key": "test-key"},
            {"X-API-Key": "test-key", "X-Laterbox-Version-Code": "not-an-int"},
            {"X-API-Key": "test-key", "X-Laterbox-Version-Code": "0"},
        ]:
            blk = client.get("/search?q=inception", headers=bad_headers)
            assert blk.status_code == 426
            assert blk.headers.get("X-Laterbox-Min-Version-Code") == "195"
            detail = blk.json()["detail"]
            assert detail["code"] == "UNSUPPORTED_APP_VERSION"
            assert detail["minimumSupportedVersionCode"] == 195
            assert detail["minimumSupportedTag"] == "v1.0.64"
            assert detail["latestStableTag"] == "v1.0.66"
            assert detail["updateUrl"].endswith("/releases/v1.0.66")

        # Missing auth still fails with 401 before 426
        unauth = client.get("/search?q=inception")
        assert unauth.status_code == 401

        # Supported version passes cleanly
        ok_eval = client.post(
            "/ai/v1/capabilities/evaluate",
            headers={"X-API-Key": "test-key", "X-Laterbox-Version-Code": "195"},
            json=eval_body,
        )
        assert ok_eval.status_code == 200

        # 3. Allowlisted endpoints (health, config bootstrap, analytics, website share, admin) NEVER blocked even on 194
        assert client.get("/health").status_code == 200
        assert client.get("/ai/v1/health").status_code == 200
        assert client.get(
            "/config/v1/published?versionCode=194",
            headers={"X-API-Key": "test-key", "X-Laterbox-Version-Code": "194"},
        ).status_code == 200
        assert client.get(
            "/config/v1/capabilities",
            headers={"X-API-Key": "test-key", "X-Laterbox-Version-Code": "194"},
        ).status_code == 200
        assert client.get(
            "/ai/v1/capabilities/manifest",
            headers={"X-API-Key": "test-key", "X-Laterbox-Version-Code": "194"},
        ).status_code == 200
        assert client.get("/config/v1/admin/published").status_code == 200
        # Website share endpoint does not carry Android version headers (503/404/200 from upstream is fine, NEVER 426)
        class _StubEngine:
            def get_details(self, clean_id: str):
                return {"subject_type": 1, "title": "Test Title", "description": "Desc"}

        monkeypatch.setattr(api, "_get_engine", lambda: _StubEngine())
        share_resp = client.get(
            "/share/v1/title/123",
            headers={"X-Laterbox-Share-Key": "web-share-secret"},
        )
        assert share_resp.status_code == 200

        # 4. Disabling enforcement immediately restores access without stale cache
        _publish_version_policy(
            min_code=0,
            mode="disabled",
            base_rev=pub_enf.revision,
        )
        restored = client.post(
            "/ai/v1/capabilities/evaluate",
            headers={"X-API-Key": "test-key", "X-Laterbox-Version-Code": "194"},
            json=eval_body,
        )
        assert restored.status_code == 200
    finally:
        api.app.dependency_overrides.pop(config_auth.require_admin_auth, None)
        set_analytics_repository_for_testing(None)
        config_service.set_config_repository_for_testing(None)
        updates.reset_update_caches()


def test_version_policy_validation_rejects_min_above_recommended_and_missing_code():
    cfg_repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(cfg_repo)
    try:
        # 1. Enforce rejects missing minimumSupportedVersionCode or recommendedVersionCode
        bad = default_config_payload().model_dump(mode="json")
        bad["versionPolicy"] = {
            "minimumSupportedVersionCode": 0,
            "recommendedVersionCode": 199,
            "enforcementEnabled": False,
            "enforcementMode": "enforce",
            "minimumSupportedTag": "",
            "recommendedTag": "v1.0.66",
            "updateMessage": "",
        }
        v_res = config_service.validate_draft_payload(bad)
        assert v_res["valid"] is False
        assert any(e["field"] == "versionPolicy.minimumSupportedVersionCode" for e in v_res["errors"])

        bad_no_rec = default_config_payload().model_dump(mode="json")
        bad_no_rec["versionPolicy"] = {
            "minimumSupportedVersionCode": 198,
            "recommendedVersionCode": 0,
            "enforcementEnabled": True,
            "enforcementMode": "enforce",
            "minimumSupportedTag": "v1.0.65",
            "recommendedTag": "",
            "updateMessage": "",
        }
        v_no_rec = config_service.validate_draft_payload(bad_no_rec)
        assert v_no_rec["valid"] is False
        assert any(e["field"] == "versionPolicy.recommendedVersionCode" for e in v_no_rec["errors"])

        # 2. Min > Rec is rejected in enforce & monitor modes
        bad["versionPolicy"]["minimumSupportedVersionCode"] = 200
        v_res2 = config_service.validate_draft_payload(bad)
        assert v_res2["valid"] is False
        assert any("exceed recommendedVersionCode" in e["message"] for e in v_res2["errors"])

        # 3. Monitor allows optional recommendation disabled (recommendedVersionCode == 0)
        mon_only = default_config_payload().model_dump(mode="json")
        mon_only["versionPolicy"] = {
            "minimumSupportedVersionCode": 198,
            "recommendedVersionCode": 0,
            "enforcementEnabled": True,
            "enforcementMode": "monitor",
            "minimumSupportedTag": "v1.0.65",
            "recommendedTag": "v1.0.67",
            "updateMessage": "",
        }
        from config.validation import validate_config_payload

        mon_model, mon_errs = validate_config_payload(mon_only)
        assert mon_errs == []
        assert mon_model is not None
        assert mon_model.versionPolicy.enforcementEnabled is False
        assert mon_model.versionPolicy.recommendedVersionCode == 0
        assert mon_model.versionPolicy.recommendedTag == ""

        # 4. Disabled clears stale min/rec values cleanly
        disabled_stale = default_config_payload().model_dump(mode="json")
        disabled_stale["versionPolicy"] = {
            "minimumSupportedVersionCode": 195,
            "recommendedVersionCode": 200,
            "enforcementEnabled": False,
            "enforcementMode": "disabled",
            "minimumSupportedTag": "v1.0.64",
            "recommendedTag": "v1.0.67",
            "updateMessage": "",
        }
        dis_model, dis_errs = validate_config_payload(disabled_stale)
        assert dis_errs == []
        assert dis_model is not None
        assert dis_model.versionPolicy.minimumSupportedVersionCode == 0
        assert dis_model.versionPolicy.minimumSupportedTag == ""
        assert dis_model.versionPolicy.recommendedVersionCode == 0
        assert dis_model.versionPolicy.recommendedTag == ""
    finally:
        config_service.set_config_repository_for_testing(None)


def test_release_catalogue_reads_release_manifest_version_code_first(monkeypatch):
    monkeypatch.setenv("LATERBOX_ALLOW_UNAUTHENTICATED_GITHUB", "1")
    updates.reset_update_caches()

    def _handler(method, url, headers, kwargs):
        _ = (headers, kwargs)
        req = httpx.Request(method, url)
        if url.endswith("/releases?per_page=100"):
            return httpx.Response(
                200,
                json=[
                    {
                        "tag_name": "v1.0.67",
                        "published_at": "2026-11-22T20:00:00Z",
                        "html_url": "https://github.com/Adetisola/Laterbox/releases/tag/v1.0.67",
                        "assets": [{"id": 9991, "name": "release-manifest.json", "updated_at": "2026-11-22T20:00:00Z"}],
                    }
                ],
                request=req,
            )
        if url.endswith("/releases/assets/9991"):
            return httpx.Response(302, headers={"Location": "https://objects.githubusercontent.com/rm67"}, request=req)
        if url == "https://objects.githubusercontent.com/rm67":
            return httpx.Response(200, json={"schemaVersion": 1, "version": "1.0.67", "versionCode": 205}, request=req)
        return httpx.Response(404, request=req)

    monkeypatch.setattr(updates, "_create_github_http_client", lambda follow_redirects=False: FakeGitHubClient(_handler))
    try:
        cat = updates.get_release_catalogue(force_refresh=True)
        assert len(cat["releases"]) == 1
        assert cat["releases"][0]["versionCode"] == 205
        assert cat["releases"][0]["releaseStatus"] == "latest"
        assert cat["releases"][0]["isLatest"] is True
    finally:
        updates.reset_update_caches()


def test_appcheck_valid_token_with_unsupported_version_returns_426_not_401(monkeypatch):
    from tests.test_support import generate_rsa_jwk, mint_appcheck_token

    security.reset_jwks_cache()
    priv, jwk = generate_rsa_jwk("kid-426")
    monkeypatch.setattr(security, "_fetch_appcheck_jwks", lambda: {"keys": [jwk]})
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "936855916350")
    monkeypatch.setenv(
        "MOVIEBOX_APPCHECK_ALLOWED_APP_IDS",
        "1:936855916350:android:faef1568ffc100c3a4a66f",
    )
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "1")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "0")
    monkeypatch.setenv("LATERBOX_POLICY_CACHE_TTL_SEC", "0")

    cfg_repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(cfg_repo)
    analytics_repo = InMemoryAnalyticsRepository()
    set_analytics_repository_for_testing(analytics_repo)
    updates.reset_update_caches()

    try:
        _publish_version_policy(
            min_code=200,
            min_tag="v1.0.67",
            rec_code=200,
            rec_tag="v1.0.67",
            mode="enforce",
            update_message="Upgrade required.",
        )

        valid_token = mint_appcheck_token(priv, kid="kid-426")
        expired_token = mint_appcheck_token(priv, kid="kid-426", exp_offset=-120)
        client = make_test_client(api.app)

        # Valid App Check token from unsupported version -> MUST return 426 (not 401!)
        blk = client.get(
            "/search?q=inception",
            headers={
                "X-Firebase-AppCheck": valid_token,
                "X-Laterbox-Client": "android",
                "X-Laterbox-Version-Code": "199",
            },
        )
        assert blk.status_code == 426
        assert blk.headers.get("X-Laterbox-Min-Version-Code") == "200"
        assert blk.json()["detail"]["code"] == "UNSUPPORTED_APP_VERSION"
        assert blk.json()["detail"]["minimumSupportedVersionCode"] == 200

        # Invalid/expired App Check token even with unsupported version -> MUST return 401
        unauth = client.get(
            "/search?q=inception",
            headers={
                "X-Firebase-AppCheck": expired_token,
                "X-Laterbox-Client": "android",
                "X-Laterbox-Version-Code": "199",
            },
        )
        assert unauth.status_code == 401

        # Allowlisted bootstrap/analytics/health paths remain 200 with valid App Check + old version
        assert client.get(
            "/config/v1/published?versionCode=199",
            headers={"X-Firebase-AppCheck": valid_token, "X-Laterbox-Version-Code": "199"},
        ).status_code == 200
        assert client.post(
            "/analytics/v1/ingest",
            headers={"X-Firebase-AppCheck": valid_token, "X-Laterbox-Version-Code": "199"},
            json={
                "events": [
                    {
                        "eventId": "ev_allow_426",
                        "eventType": "app_session_started",
                        "installId": "inst_426_01",
                        "sessionId": "sess_426_01",
                        "versionCode": 199,
                        "versionName": "1.0.66",
                        "timestampMs": 1700000000000,
                    }
                ]
            },
        ).status_code == 200
        assert client.get("/health").status_code == 200
    finally:
        set_analytics_repository_for_testing(None)
        config_service.set_config_repository_for_testing(None)
        updates.reset_update_caches()
        security.reset_jwks_cache()


def test_version_enforcement_boundary_62_to_73_and_unicode_digit_header(monkeypatch):
    token = setup_appcheck_env(monkeypatch, kid="kid-63-72")
    monkeypatch.setenv("LATERBOX_POLICY_CACHE_TTL_SEC", "0")

    cfg_repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(cfg_repo)
    analytics_repo = InMemoryAnalyticsRepository()
    set_analytics_repository_for_testing(analytics_repo)
    updates.reset_update_caches()

    try:
        _publish_version_policy(
            min_code=63,
            min_tag="v1.0.63",
            rec_code=72,
            rec_tag="v1.0.72",
            mode="enforce",
            update_message="Update to build 72 to continue.",
        )
        client = make_test_client(api.app)
        eval_body = {"capabilities": ["movies_tv_enabled"]}

        # Build 62 (< min 63) MUST be blocked with HTTP 426
        r62 = client.post(
            "/ai/v1/capabilities/evaluate",
            headers={
                "X-Firebase-AppCheck": token,
                "X-Laterbox-Client": "android",
                "X-Laterbox-Version-Code": "62",
            },
            json=eval_body,
        )
        assert r62.status_code == 426
        assert r62.json()["detail"]["code"] == "UNSUPPORTED_APP_VERSION"
        assert r62.json()["detail"]["minimumSupportedVersionCode"] == 63
        assert r62.json()["detail"]["recommendedVersionCode"] == 72

        # Builds 63, 64, 71, 72, 73 (>= min 63) MUST succeed on protected API routes
        for code in (63, 64, 71, 72, 73):
            resp = client.post(
                "/ai/v1/capabilities/evaluate",
                headers={
                    "X-Firebase-AppCheck": token,
                    "X-Laterbox-Client": "android",
                    "X-Laterbox-Version-Code": str(code),
                },
                json=eval_body,
            )
            assert resp.status_code == 200, f"Expected 200 for versionCode={code}, got {resp.status_code}: {resp.text}"

        # Unicode superscript '²' passes str.isdigit() in Python; must return malformed_version cleanly, NEVER 500
        class _FakeReq:
            headers = {"x-laterbox-version-code": "²"}
            query_params = {}

        assert security._parse_client_version_code(_FakeReq()) == (None, "malformed_version")
        r_malformed = client.post(
            "/ai/v1/capabilities/evaluate",
            headers={
                "X-Firebase-AppCheck": token,
                "X-Laterbox-Client": "android",
                "X-Laterbox-Version-Code": "v1.0.72",
            },
            json=eval_body,
        )
        assert r_malformed.status_code == 426
        assert r_malformed.json()["detail"]["reason"] == "malformed_version"
    finally:
        set_analytics_repository_for_testing(None)
        config_service.set_config_repository_for_testing(None)
        updates.reset_update_caches()
        security.reset_jwks_cache()


def test_analytics_enforcement_flush_error_is_non_blocking_and_resets_cache(monkeypatch, caplog):
    from analytics.repository import FirestoreAnalyticsRepository

    class _FailingDoc:
        def set(self, payload, merge=True, timeout=None):
            _ = (payload, merge, timeout)
            raise RuntimeError("simulated grpc transport drop")

    class _FailingCol:
        def document(self, doc_id):
            _ = doc_id
            return _FailingDoc()

    class _FailingDb:
        def collection(self, name):
            _ = name
            return _FailingCol()

    repo = FirestoreAnalyticsRepository(prefix="laterbox")
    fake_db = _FailingDb()
    repo._cached_db = fake_db
    repo._cached_db_id = ""
    monkeypatch.setattr(repo, "_db", lambda: fake_db)

    with repo._enforcement_lock:
        repo._pending_enforcement[("2026-11-23", "15", "supported")] = 2

    repo.flush_version_enforcement_checks()
    assert repo._cached_db is None
    assert "Version-enforcement telemetry flush failed" in caplog.text


# --- Website service HMAC tests ---


def _make_web_service_header(
    method: str,
    path_template: str,
    query: str = "",
    secret: str = "test-web-service-secret",
    timestamp: int | None = None,
    nonce: str | None = None,
    body: str | None = None,
    tamper: bool = False,
) -> str:
    """Builds an X-Laterbox-Web-Service header matching the website signer."""
    ts = timestamp if timestamp is not None else int(time.time())
    if nonce is None:
        nonce = _secrets.token_hex(16)
    body_hash = hashlib.sha256(body.encode("utf-8")).hexdigest() if body else ""
    canonical = "\n".join(["v1", method.upper(), path_template, _canonicalize_query(query), str(ts), nonce, body_hash])
    sig = hmac_mod.new(secret.encode("utf-8"), canonical.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"v1={ts}.{nonce}.{'0' * 64 if tamper else sig}"


def _publish_enforce_policy(monkeypatch, min_code: int = 100):
    cfg_repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(cfg_repo)
    analytics_repo = InMemoryAnalyticsRepository()
    set_analytics_repository_for_testing(analytics_repo)
    updates.reset_update_caches()
    cfg = default_config_payload().model_dump(mode="json")
    cfg["versionPolicy"] = {
        "minimumSupportedVersionCode": min_code,
        "recommendedVersionCode": min_code + 10,
        "enforcementEnabled": True,
        "enforcementMode": "enforce",
        "minimumSupportedTag": f"v{min_code}.0.0",
        "recommendedTag": f"v{min_code + 10}.0.0",
        "updateMessage": "Please update",
    }
    return config_service.publish_draft(
        raw_config=cfg,
        expected_base_revision=0,
        summary="Set enforce policy",
        actor=AdminPrincipal(uid="admin_1", email="admin@laterbox.app"),
    )


def _reset_test_env():
    set_analytics_repository_for_testing(None)
    config_service.set_config_repository_for_testing(None)
    updates.reset_update_caches()
    security.nonce_store.clear()


@pytest.fixture()
def web_hmac_client(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")
    monkeypatch.setenv("LATERBOX_WEB_SERVICE_KEY", "test-web-service-secret")
    _publish_enforce_policy(monkeypatch, min_code=100)
    try:
        yield make_test_client(api.app)
    finally:
        _reset_test_env()


def _web_headers(client_type: str = "web", web_sig: str | None = None, **extra: str) -> dict[str, str]:
    hdrs = {"X-API-Key": "test-key", "X-Laterbox-Client": client_type, **extra}
    if web_sig is not None:
        hdrs["X-Laterbox-Web-Service"] = web_sig
    return hdrs


def test_website_hmac_valid_signature_exempts_version_enforcement(web_hmac_client):
    resp = web_hmac_client.get("/home", headers=_web_headers(web_sig=_make_web_service_header("GET", "/home")))
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"


def test_website_hmac_valid_signature_on_post_route_exempts(web_hmac_client):
    body = '{"url":"https://x.com/user/status/123"}'
    hdr = _make_web_service_header("POST", "/api/inbox/resolve/twitter", body=body)
    resp = web_hmac_client.post(
        "/api/inbox/resolve/twitter",
        headers=_web_headers(web_sig=hdr, **{"Content-Type": "application/json"}),
        content=body,
    )
    assert resp.status_code != 426, f"Expected not-426, got {resp.status_code}"


@pytest.mark.parametrize(
    "case,header_factory,unset_secret",
    [
        ("invalid_sig", lambda: _make_web_service_header("GET", "/home", tamper=True), False),
        ("missing_sig", lambda: None, False),
        ("expired_ts", lambda: _make_web_service_header("GET", "/home", timestamp=int(time.time()) - 120), False),
        ("future_ts", lambda: _make_web_service_header("GET", "/home", timestamp=int(time.time()) + 120), False),
        ("malformed_ts", lambda: "v1=notatime.testnonce0123456789abcdef." + "a" * 64, False),
        ("malformed_nonce", lambda: f"v1={int(time.time())}.." + "a" * 64, False),
        ("forged_client_no_secret", lambda: None, True),
        ("missing_secret", lambda: _make_web_service_header("GET", "/home", secret="wrong-secret"), True),
    ],
)
def test_website_hmac_rejected_cases_return_426(web_hmac_client, monkeypatch, case, header_factory, unset_secret):
    if unset_secret:
        monkeypatch.delenv("LATERBOX_WEB_SERVICE_KEY", raising=False)
    resp = web_hmac_client.get("/home", headers=_web_headers(web_sig=header_factory()))
    assert resp.status_code == 426, f"{case}: expected 426, got {resp.status_code}"


@pytest.mark.parametrize(
    "path,sign_query,req_query",
    [
        ("/movies", "a=1&b=2", "b=2&a=1"),
        ("/search", "a=1&a=2", "a=1&a=2"),
        ("/search", "q=hello world", "q=hello%20world"),
        ("/search", "q=a%2Bb", "q=a%2Bb"),
        ("/search", "q=a%25b", "q=a%25b"),
        ("/search", "q=é", "q=%C3%A9"),
        ("/search", "a=&b=1", "a=&b=1"),
        ("/search", "flag", "flag"),
        ("/search", "q=hello+world", "q=hello%20world"),
    ],
)
def test_website_hmac_canonical_query_variants_exempt(web_hmac_client, path, sign_query, req_query):
    hdr = _make_web_service_header("GET", path, query=sign_query)
    resp = web_hmac_client.get(f"{path}?{req_query}", headers=_web_headers(web_sig=hdr))
    assert resp.status_code != 426, f"Expected not-426 for {path}?{req_query}, got {resp.status_code}"


@pytest.mark.parametrize(
    "sign_path,req_path,sign_query,req_query",
    [
        ("/detail/12345", "/detail/67890", "", ""),
        ("/search", "/search", "q=apple", "q=banana"),
    ],
)
def test_website_hmac_path_or_query_mismatch_invalidates_signature(
    web_hmac_client, sign_path, req_path, sign_query, req_query
):
    suffix = f"?{req_query}" if req_query else ""
    bad_hdr = _make_web_service_header("GET", sign_path, query=sign_query)
    assert web_hmac_client.get(f"{req_path}{suffix}", headers=_web_headers(web_sig=bad_hdr)).status_code == 426
    good_hdr = _make_web_service_header("GET", req_path, query=req_query)
    assert web_hmac_client.get(f"{req_path}{suffix}", headers=_web_headers(web_sig=good_hdr)).status_code != 426


def test_android_version_header_enforcement(web_hmac_client, monkeypatch):
    monkeypatch.delenv("LATERBOX_WEB_SERVICE_KEY", raising=False)
    assert web_hmac_client.get("/home", headers=_web_headers("android")).status_code == 426
    assert web_hmac_client.get(
        "/home", headers=_web_headers("android", **{"X-Laterbox-Version-Code": "200"})
    ).status_code == 200


@pytest.mark.parametrize("path", ["/config/v1/published", "/config/v1/admin/overview"])
def test_website_hmac_unapproved_route_does_not_grant_exemption(web_hmac_client, path):
    hdr = _make_web_service_header("GET", path)
    resp = web_hmac_client.get(path, headers=_web_headers(web_sig=hdr))
    assert resp.status_code != 426, f"Expected not-426, got {resp.status_code}"


def test_website_hmac_replayed_nonce_rejected(web_hmac_client):
    header = _make_web_service_header("GET", "/home", nonce="replay-test-nonce-1234567890")
    assert web_hmac_client.get("/home", headers=_web_headers(web_sig=header)).status_code != 426
    assert web_hmac_client.get("/home", headers=_web_headers(web_sig=header)).status_code == 426


def test_website_hmac_modified_body_invalidates(web_hmac_client):
    header_a = _make_web_service_header(
        "POST", "/api/inbox/resolve/twitter", body='{"url":"https://x.com/user/status/123"}'
    )
    resp = web_hmac_client.post(
        "/api/inbox/resolve/twitter",
        headers=_web_headers(web_sig=header_a, **{"Content-Type": "application/json"}),
        content='{"url":"https://x.com/user/status/999"}',
    )
    assert resp.status_code == 426, f"Body mismatch: expected 426, got {resp.status_code}"
