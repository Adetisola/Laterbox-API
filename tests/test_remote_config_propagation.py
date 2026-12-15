"""Regression tests for Remote Configuration propagation, single-flight isolation, and diagnostics."""

from __future__ import annotations

import threading
import time

from fastapi.testclient import TestClient

import api
from config import service as config_service
from config.models import AdminPrincipal, default_config_payload
from config.repository import InMemoryConfigRepository
import security


def _setup_appcheck(monkeypatch) -> str:
    monkeypatch.setattr(security, "require_api_auth", lambda: None)
    api.app.dependency_overrides[security.require_api_auth] = lambda: None
    return "test-appcheck-token"


def test_public_config_45s_ttl_and_diagnostic_headers_on_200_and_304(monkeypatch):
    repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(repo)
    _setup_appcheck(monkeypatch)
    try:
        client = TestClient(api.app)
        resp1 = client.get("/config/v1/published?versionCode=98")
        assert resp1.status_code == 200
        assert resp1.headers["X-Laterbox-Config-Cache"] == "miss"
        assert resp1.headers["X-Laterbox-Config-Revision"] == str(resp1.json()["revision"])
        assert resp1.headers["X-Laterbox-Config-Published-At"] == resp1.json()["publishedAt"]
        assert resp1.headers["X-Laterbox-Config-Cache-Age-Sec"] == "0"
        etag = resp1.headers["ETag"]

        # Within 45s -> cache hit + 304 Not Modified with diagnostic headers
        with config_service._state_lock:
            config_service._published_cache["fetched_at"] -= 25.0
        resp2 = client.get("/config/v1/published?versionCode=98", headers={"If-None-Match": etag})
        assert resp2.status_code == 304
        assert resp2.headers["X-Laterbox-Config-Cache"] == "hit"
        assert resp2.headers["X-Laterbox-Config-Revision"] == str(resp1.json()["revision"])
        assert int(resp2.headers["X-Laterbox-Config-Cache-Age-Sec"]) >= 24

        # After 45s -> cache expires and refreshes authoritatively (simulating another Vercel worker)
        with config_service._state_lock:
            config_service._published_cache["fetched_at"] -= 25.0  # total age ~50s > 45s
        resp3 = client.get("/config/v1/published?versionCode=98")
        assert resp3.status_code == 200
        assert resp3.headers["X-Laterbox-Config-Cache"] == "miss"
        assert resp3.headers["X-Laterbox-Config-Cache-Age-Sec"] == "0"
    finally:
        api.app.dependency_overrides.clear()
        config_service.set_config_repository_for_testing(None)


def test_policy_swr_defaults_are_30s_soft_and_60s_hard():
    soft = config_service.get_policy_cache_ttl_sec()
    hard = config_service.get_policy_cache_hard_ttl_sec(soft)
    assert soft == 30.0
    assert hard == 60.0
    assert hard > soft


def test_force_refresh_uses_separate_single_flight_key_and_bypasses_stale_cache():
    repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(repo)
    try:
        rec1, status1 = config_service.get_published_cached(ttl_override_sec=45.0)
        assert status1 == "miss"

        # Publish directly to repo (simulating a publish handled by a DIFFERENT Vercel serverless worker)
        admin = AdminPrincipal(uid="admin-1", email="admin@laterbox.xyz")
        cand = default_config_payload()
        cand.versionPolicy.enforcementMode = "enforce"
        cand.versionPolicy.enforcementEnabled = True
        cand.versionPolicy.minimumSupportedVersionCode = 90
        cand.versionPolicy.recommendedVersionCode = 98
        pub = repo.publish_draft(
            expected_base_revision=rec1.revision,
            summary="Enforce 98 on other worker",
            actor=admin,
            config=cand,
        )

        # Ordinary cached read still sees old rev within 45s
        rec_cached, status_cached = config_service.get_published_cached(ttl_override_sec=45.0)
        assert status_cached == "hit"
        assert rec_cached.revision == rec1.revision

        # Forced refresh (?refresh=true) immediately bypasses cache and returns new revision
        rec_forced, status_forced = config_service.get_published_cached(force_refresh=True, ttl_override_sec=45.0)
        assert status_forced == "miss"
        assert rec_forced.revision == pub.revision
        assert rec_forced.config.versionPolicy.recommendedVersionCode == 98
    finally:
        config_service.set_config_repository_for_testing(None)


def test_admin_overview_reads_authoritative_published_even_when_worker_cache_is_stale():
    repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(repo)
    try:
        # Warm this worker's cache with initial rev 0
        rec1, _ = config_service.get_published_cached(ttl_override_sec=300.0)
        assert rec1.revision == 0

        # Simulate another worker publishing rev 1 directly to Firestore
        admin = AdminPrincipal(uid="admin-1", email="admin@laterbox.xyz")
        cand = default_config_payload()
        cand.maintenance.enabled = True
        cand.maintenance.mode = "partial"
        cand.maintenance.message = "Scheduled check"
        pub2 = repo.publish_draft(
            expected_base_revision=rec1.revision,
            summary="Other worker publish",
            actor=admin,
            config=cand,
        )

        # Admin overview MUST see rev 2 authoritatively (not stale cached rev 1)
        ov = config_service.get_admin_overview()
        assert ov["publishedRevision"] == pub2.revision
        assert ov["hasUnpublishedChanges"] is False
        assert ov["publicCacheTtlSec"] == 45
        assert ov["policyCacheTtlSec"] == 30
        assert ov["publishedEtag"] == pub2.etag
    finally:
        config_service.set_config_repository_for_testing(None)


def test_stale_fallback_sets_stale_header_even_on_forced_refresh(monkeypatch):
    repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(repo)
    _setup_appcheck(monkeypatch)
    try:
        client = TestClient(api.app)
        resp1 = client.get("/config/v1/published?versionCode=98")
        assert resp1.status_code == 200
        etag = resp1.headers["ETag"]

        # Simulate Firestore outage on next forced refresh
        def _boom():
            raise RuntimeError("Firestore transient error")

        monkeypatch.setattr(repo, "get_published", _boom)
        resp2 = client.get(
            "/config/v1/published?versionCode=98&refresh=true",
            headers={"If-None-Match": etag},
        )
        assert resp2.status_code == 304
        assert resp2.headers["X-Laterbox-Config-Cache"] == "stale"
    finally:
        api.app.dependency_overrides.clear()
        config_service.set_config_repository_for_testing(None)
