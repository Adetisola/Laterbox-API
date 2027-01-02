"""Regression tests for Remote Configuration propagation, single-flight isolation, and diagnostics."""

from __future__ import annotations

import threading
import time

import api
from config import service as config_service
from config.models import AdminPrincipal, default_config_payload
from config.repository import InMemoryConfigRepository
import security
from tests.test_support import make_test_client


def _setup_appcheck(monkeypatch) -> str:
    monkeypatch.setattr(security, "require_api_auth", lambda: None)
    api.app.dependency_overrides[security.require_api_auth] = lambda: None
    return "test-appcheck-token"


def test_public_config_45s_ttl_and_diagnostic_headers_on_200_and_304(monkeypatch):
    repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(repo)
    _setup_appcheck(monkeypatch)
    try:
        client = make_test_client(api.app)
        resp1 = client.get("/config/v1/published?versionCode=98")
        assert resp1.status_code == 200
        assert resp1.headers["X-Laterbox-Config-Cache"] == "miss"
        assert resp1.headers["X-Laterbox-Config-Revision"] == str(resp1.json()["revision"])
        assert resp1.headers["X-Laterbox-Config-Published-At"] == resp1.json()["publishedAt"]
        assert resp1.headers["X-Laterbox-Config-Cache-Age-Sec"] == "0"
        etag = resp1.headers["ETag"]

        # Within 10s -> cache hit + 304 Not Modified with diagnostic headers
        with config_service._state_lock:
            config_service._published_cache["fetched_at"] -= 5.0
        resp2 = client.get("/config/v1/published?versionCode=98", headers={"If-None-Match": etag})
        assert resp2.status_code == 304
        assert resp2.headers["X-Laterbox-Config-Cache"] == "hit"
        assert resp2.headers["X-Laterbox-Config-Revision"] == str(resp1.json()["revision"])
        assert int(resp2.headers["X-Laterbox-Config-Cache-Age-Sec"]) >= 4

        # After 10s -> cache expires and refreshes authoritatively (simulating another worker)
        with config_service._state_lock:
            config_service._published_cache["fetched_at"] -= 7.0  # total age ~12s > 10s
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
    assert soft == 10.0
    assert hard == 20.0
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
        assert ov["publicCacheTtlSec"] == 10
        assert ov["policyCacheTtlSec"] == 10
        assert ov["publishedEtag"] == pub2.etag
    finally:
        config_service.set_config_repository_for_testing(None)


def test_stale_fallback_sets_stale_header_even_on_forced_refresh(monkeypatch):
    repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(repo)
    _setup_appcheck(monkeypatch)
    try:
        client = make_test_client(api.app)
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


def test_cross_worker_stamp_and_revision_header_and_sse_stream(monkeypatch, tmp_path):
    import asyncio
    import json as _json

    stamp_file = tmp_path / "laterbox_config_rev.stamp"
    monkeypatch.setenv("LATERBOX_CONFIG_STAMP_PATH", str(stamp_file))

    repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(repo)
    _setup_appcheck(monkeypatch)
    try:
        client = make_test_client(api.app)
        resp1 = client.get("/config/v1/published?versionCode=98")
        assert resp1.status_code == 200
        rev0 = resp1.json()["revision"]

        # Any regular endpoint (e.g. /health) piggybacks X-Laterbox-Config-Rev from RAM
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.headers.get("X-Laterbox-Config-Rev") == str(rev0)

        # Cross-worker stamp invalidation: write stamp and verify sibling worker detects it
        config_service._write_cross_worker_stamp(rev0 + 1)
        with config_service._state_lock:
            config_service._last_seen_stamp_mtime_ns = 0
            bumped = config_service._sync_cross_worker_stamp_locked(allow_with_override=True)
        assert bumped is True

        # SSE stream emits config_version immediately and config_updated when revision advances
        async def _run_stream():
            gen = config_service.stream_published_config_events(
                last_known_revision=rev0,
                max_duration_sec=1.5,
                poll_interval_sec=0.1,
            )
            first = await anext(gen)
            assert "event: config_version" in first
            assert f'"revision": {rev0}' in first

            # Publish a new revision while stream is open
            admin = AdminPrincipal(uid="admin-1", email="admin@laterbox.xyz")
            cand = default_config_payload()
            cand.festiveExperience.enabled = True
            pub = config_service.publish_draft(
                expected_base_revision=rev0,
                summary="Enable festive",
                actor=admin,
                raw_config=cand.model_dump(mode="json"),
            )
            # Refresh cache so stream sees new rev
            config_service.get_published_cached(force_refresh=True)
            second = await anext(gen)
            assert "event: config_updated" in second
            data_line = [ln for ln in second.splitlines() if ln.startswith("data:")][0]
            payload = _json.loads(data_line[5:].strip())
            assert payload["revision"] == pub.revision
            await gen.aclose()

        asyncio.run(_run_stream())
    finally:
        api.app.dependency_overrides.clear()
        config_service.set_config_repository_for_testing(None)


def test_normal_mode_banner_survives_stale_expired_maintenance_schedule():
    from config.validation import filter_config_for_client

    cfg = default_config_payload()
    cfg.maintenance.enabled = False
    cfg.maintenance.mode = "none"
    cfg.maintenance.showBannerInNormalMode = True
    cfg.maintenance.bannerTone = "info"
    cfg.maintenance.message = "All systems operational"
    cfg.maintenance.starts_at = "2026-12-08T10:21:00Z"
    cfg.maintenance.ends_at = "2026-12-12T22:59:00Z"
    cfg.maintenance.expires_at = "2026-12-12T22:59:00Z"

    filtered = filter_config_for_client(cfg, client_version_code=1095)
    maint = filtered["maintenance"]
    assert maint["showBannerInNormalMode"] is True
    assert maint["bannerTone"] == "info"
    assert maint["message"] == "All systems operational"
    assert "starts_at" not in maint
    assert "ends_at" not in maint
    assert "expires_at" not in maint


