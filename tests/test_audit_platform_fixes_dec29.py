"""Regression tests for platform audit fixes across API, analytics, gateway, config, watch party, and security."""

from __future__ import annotations

import asyncio
import os
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from starlette.requests import Request

import api
import security
from ai import orchestrator as ai_orchestrator
from analytics.models import AnalyticsEventInput
from analytics.repository import FirestoreAnalyticsRepository, InMemoryAnalyticsRepository
from config.models import AdminPrincipal, ConfigPayload, MaintenanceConfig
from config.repository import FirestoreConfigRepository
from config import service as config_service
from config.validation import filter_config_for_client
from gateway.models import GatewayError, GatewayErrorKind, GatewayRuntimeConfig
from gateway.service import ModelGateway
from notifications_intel.models import NotificationEventInput
from notifications_intel.repository import InMemoryNotificationsRepository
from segments.resolver import _verify_mapping
from status_monitoring import checker as status_checker
from storage.sqlite_firestore import SqliteFirestoreClient
from watch_party import routes as watch_party_routes
from watch_party.repository import (
    SOLE_ACTIVE_CALIBRATION_LIVE_MS,
    WatchPartyRepository,
    set_watch_party_repository_for_testing,
)


def _make_request(*, client_host: str, headers: list[tuple[bytes, bytes]] | None = None) -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/home",
            "query_string": b"",
            "headers": headers or [],
            "client": (client_host, 54321),
        }
    )


class PlatformAuditFixesTests(unittest.TestCase):
    def test_dashboard_html_eliminates_raw_innerhtml_interpolation(self) -> None:
        resp = asyncio.run(api.dashboard())
        body = resp.body.decode("utf-8") if isinstance(resp.body, (bytes, bytearray)) else str(resp.body)
        self.assertNotIn("dropdownList.innerHTML =", body)
        self.assertNotIn("streamList.innerHTML = streams.map", body)
        self.assertNotIn("subPicker.innerHTML =", body)
        self.assertIn("safeHttpUrl", body)

    def test_httpx_defaults_to_http1_and_retries_transient_protocol_error(self) -> None:
        with patch.dict(os.environ, {"MOVIEBOX_HTTP2": ""}, clear=False):
            engine = api.MovieBoxEngine()
            engine._prefer_httpx = True

            class FakeRemoteProtocolError(Exception):
                pass

            FakeRemoteProtocolError.__name__ = "RemoteProtocolError"

            ok_resp = MagicMock(status_code=200)
            bad_sess = MagicMock(is_closed=False)
            bad_sess.get.side_effect = FakeRemoteProtocolError("server disconnected")
            good_sess = MagicMock(is_closed=False)
            good_sess.get.return_value = ok_resp

            engine._shared_httpx_client = bad_sess
            with patch.object(engine, "_create_session", return_value=good_sess):
                resp = engine._http_get("https://h5-api.aoneroom.com/home")
            self.assertIs(resp, ok_resp)
            self.assertEqual(bad_sess.get.call_count, 1)
            self.assertEqual(good_sess.get.call_count, 1)

    def test_status_probe_exception_does_not_escalate_catalogue_to_outage(self) -> None:
        res = status_checker.run_status_check(
            prev_streaks={},
            analytics_overview={},
            traffic_overview={},
            maintenance_state=(False, "none"),
            catalogue_probe_fn=lambda: (False, 250, "Catalogue probe error (RemoteProtocolError).", "probe_exception", None),
            search_probe_fn=lambda: (True, 100, "ok", None),
            stream_probe_fn=lambda sid=None: ((True, 120, "ok", None), (True, 100, "ok", None)),
            firestore_probe_fn=lambda: (True, 20, "ok", None),
            auth_ready_fn=lambda: (True, "ok"),
        )
        self.assertEqual(res.services["catalogue"].status, "degraded")
        self.assertTrue(res.services["catalogue"].monitoringError)

    def test_gateway_quota_exhausted_escalates_cooldown_and_opens_project_cooldown(self) -> None:
        gw = ModelGateway()
        policy = GatewayRuntimeConfig(projectQuotaCooldownSec=20.0)
        err = GatewayError(GatewayErrorKind.QUOTA_EXHAUSTED, "429 quota exhausted")
        gw._record_failure("gemini-2.5-flash", err, policy, task="homepage_composition")
        now = time.monotonic()
        self.assertGreaterEqual(gw._model_open_until["gemini-2.5-flash"] - now, 100.0)
        self.assertEqual(gw._project_quota_open_until, 0.0)

        gw._record_failure("gemini-2.5-flash-lite", err, policy, task="homepage_composition")
        self.assertGreaterEqual(gw._project_quota_open_until - time.monotonic(), 100.0)

    def test_watch_retention_counts_playback_errors_dedups_qualified_and_sums_rebuffers(self) -> None:
        repo = InMemoryAnalyticsRepository()
        now_ms = int(time.time() * 1000)
        base = dict(installId="inst_audit_q1", sessionId="sess_audit_q1", versionCode=236, versionName="1.1.0")
        events = [
            AnalyticsEventInput(
                eventId="ev_start_001",
                eventType="watch_session_started",
                timestampMs=now_ms,
                entryPoint="movie_player",
                **base,
            ),
            AnalyticsEventInput(
                eventId="ev_ff_001",
                eventType="first_frame_rendered",
                timestampMs=now_ms + 1000,
                entryPoint="movie_player",
                **base,
            ),
            AnalyticsEventInput(
                eventId="ev_meaningful_001",
                eventType="meaningful_playback",
                timestampMs=now_ms + 180_000,
                qualifiedWatch=True,
                actualWatchMs=180_000,
                entryPoint="movie_player",
                **base,
            ),
            AnalyticsEventInput(
                eventId="ev_complete_001",
                eventType="playback_completed",
                timestampMs=now_ms + 300_000,
                qualifiedWatch=True,
                actualWatchMs=300_000,
                entryPoint="movie_player",
                **base,
            ),
            AnalyticsEventInput(
                eventId="ev_rebuf_001",
                eventType="performance_metric",
                timestampMs=now_ms + 310_000,
                metricName="playback_rebuffer_count",
                durationMs=4,
                **base,
            ),
            AnalyticsEventInput(
                eventId="ev_err_stream_001",
                eventType="app_error_observed",
                timestampMs=now_ms + 320_000,
                errorCategory="stream_resolution_failed",
                **base,
            ),
        ]
        repo.ingest_events(events, now_ms=now_ms + 320_000)
        wr = repo.get_watch_retention_overview(days=7, now_ms=now_ms + 320_000)
        self.assertEqual(wr["watchFunnel"]["meaningfulWatch"], 1)
        self.assertEqual(wr["watchFunnel"]["qualifiedWatch"], 1)
        self.assertEqual(wr["playbackQuality"]["rebufferCount"], 4)
        fail_cats = {c["category"]: c["count"] for c in wr["playbackQuality"]["failureCategories"]}
        self.assertEqual(fail_cats.get("stream_resolution_failed"), 1)

        ov = repo.get_overview(range_key="7d", now_ms=now_ms + 320_000)
        perf_by_id = {p["id"]: p for p in ov["performanceSummary"]}
        self.assertEqual(perf_by_id["playback_rebuffer_count"]["unit"], "count")

    def test_analytics_windows_snapshot_cache_patches_in_place_at_2000_limit(self) -> None:
        repo = FirestoreAnalyticsRepository(prefix="testlb")
        now_ms = int(time.time() * 1000)
        seed_docs = [
            {"sessionId": f"s_{i}", "endMs": now_ms - i * 1000, "startMs": now_ms - i * 1000 - 5000}
            for i in range(2000)
        ]
        repo._windows_snapshot_cache = (now_ms - 86_400_000, seed_docs, 2000, time.monotonic() + 300.0)
        repo._refresh_analytics_snapshots(
            installs={},
            windows={"s_new": {"sessionId": "s_new", "endMs": now_ms + 5000, "startMs": now_ms}},
            current_ms=now_ms + 5000,
        )
        self.assertIsNotNone(repo._windows_snapshot_cache)
        _, updated_docs, count, _ = repo._windows_snapshot_cache
        self.assertEqual(len(updated_docs), 2000)
        self.assertEqual(updated_docs[0]["sessionId"], "s_new")
        self.assertEqual(count, 2000)

    def test_notifications_evaluated_emitted_reflects_actual_evaluated_count(self) -> None:
        repo = InMemoryNotificationsRepository()
        now_ms = int(time.time() * 1000)
        repo.ingest_events(
            [
                NotificationEventInput(
                    eventId="notif_eval_0001",
                    installId="inst_notif_n1",
                    domain="movies_tv",
                    category="movies_resume",
                    tier=3,
                    outcome="evaluated",
                    timestampMs=now_ms,
                )
            ],
            now_ms=now_ms,
        )
        overview = repo.get_overview(range_key="7d", now_ms=now_ms)
        self.assertTrue(overview["telemetryCapabilities"]["evaluatedEmitted"])

    def test_config_publish_audit_id_is_deterministic_per_revision(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = SqliteFirestoreClient(os.path.join(tmpdir, "cfg.db"))
            try:
                repo = FirestoreConfigRepository(db_client=db, prefix="testcfg")
                actor = AdminPrincipal(uid="admin1", email="admin@laterbox.xyz", authMode="test")
                pub = repo.publish_draft(
                    expected_base_revision=0,
                    summary="Festive update",
                    actor=actor,
                    config=ConfigPayload(),
                )
                audits = repo.list_audit_events(limit=10)
                self.assertEqual(len(audits), 1)
                self.assertEqual(audits[0].id, f"publish-{pub.revision}")
            finally:
                db.close()

    def test_config_split_firebase_env_and_malformed_starts_at(self) -> None:
        with patch.dict(
            os.environ,
            {
                "FIREBASE_SERVICE_ACCOUNT_JSON": "",
                "FIREBASE_CREDENTIALS_JSON": "",
                "GOOGLE_APPLICATION_CREDENTIALS": "",
                "FIREBASE_PROJECT_ID": "proj-1",
                "FIREBASE_CLIENT_EMAIL": "svc@proj-1.iam.gserviceaccount.com",
                "FIREBASE_PRIVATE_KEY": "-----BEGIN PRIVATE KEY-----\\nabc\\n-----END PRIVATE KEY-----",
            },
            clear=False,
        ):
            orig_override = config_service._repo_override
            orig_cache = config_service._published_cache
            try:
                config_service._repo_override = None
                config_service._published_cache = None
                self.assertTrue(config_service._is_repo_configured_fast())
            finally:
                config_service._repo_override = orig_override
                config_service._published_cache = orig_cache

        cfg = ConfigPayload(
            maintenance=MaintenanceConfig(
                enabled=False,
                showBannerInNormalMode=True,
                starts_at="not-an-iso-timestamp",
                ends_at="2020-01-01T00:00:00Z",
            )
        )
        filtered = filter_config_for_client(cfg, client_version_code=236)
        self.assertIsInstance(filtered, dict)

    def test_security_proxy_hops_never_trusts_public_peer_and_guest_routes_present(self) -> None:
        with patch.dict(os.environ, {"VERCEL": "", "LATERBOX_TRUSTED_PROXY_HOPS": "1"}, clear=False):
            req_public = _make_request(
                client_host="8.8.8.8",
                headers=[(b"x-forwarded-for", b"1.2.3.4"), (b"x-real-ip", b"5.6.7.8")],
            )
            self.assertEqual(security.resolve_trusted_client_ip(req_public), "8.8.8.8")

            req_proxy = _make_request(
                client_host="172.18.0.2",
                headers=[(b"x-forwarded-for", b"not-an-ip, 198.51.100.42")],
            )
            self.assertEqual(security.resolve_trusted_client_ip(req_proxy), "198.51.100.42")

        for route in [
            ("GET", "/api/movies"),
            ("GET", "/api/tv-series"),
            ("GET", "/api/browse"),
            ("GET", "/api/catalogue"),
            ("POST", "/ai/v1/chat/summarize"),
        ]:
            self.assertIn(route, security.GUEST_ALLOWED_ROUTES)

    def test_watch_party_sole_non_host_guest_cannot_calibrate_duration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            now = [1_700_000_000_000]
            db = SqliteFirestoreClient(os.path.join(tmpdir, "wp.db"))
            repo = WatchPartyRepository(client=db, now_ms_fn=lambda: now[0], immediate_lead_seconds=10, stale_presence_ms=45_000)
            set_watch_party_repository_for_testing(repo)
            try:
                with patch.dict(
                    os.environ,
                    {
                        "MOVIEBOX_REQUIRE_AUTH": "0",
                        "MOVIEBOX_REQUIRE_APPCHECK": "0",
                        "MOVIEBOX_API_KEY": "",
                    },
                    clear=False,
                ), patch.object(watch_party_routes, "_runtime_lookup_fn", None):
                    client = TestClient(api.app)
                    create_resp = client.post(
                        "/watch-party/v1/rooms",
                        headers={"X-Laterbox-Install-Id": "host-install-1"},
                        json={
                            "party_name": "Calibration Guard Test",
                            "content_type": "movie",
                            "provider_id": "moviebox",
                            "subject_id": "998877",
                            "content_title": "Long Movie",
                            "start_mode": "now",
                        },
                    )
                    self.assertIn(create_resp.status_code, (200, 201), create_resp.text)
                    token = create_resp.json()["invite_token"]

                    join_resp = client.post(
                        f"/watch-party/v1/rooms/{token}/join",
                        headers={"X-Laterbox-Install-Id": "guest-install-1"},
                        json={"alias": "Guest"},
                    )
                    self.assertEqual(join_resp.status_code, 200, join_resp.text)
                    guest_sid = join_resp.json()["my_participant"]["session_id"]

                    # Advance past immediate lead + host stale presence + sole-active calibration window
                    now[0] += 15_000 + max(SOLE_ACTIVE_CALIBRATION_LIVE_MS, 60_000) + 10_000
                    hb1 = client.post(
                        f"/watch-party/v1/rooms/{token}/heartbeat",
                        headers={"X-Laterbox-Install-Id": "guest-install-1"},
                        json={"session_id": guest_sid, "reported_duration_ms": 200_000},
                    )
                    self.assertEqual(hb1.status_code, 200, hb1.text)
                    hb2 = client.post(
                        f"/watch-party/v1/rooms/{token}/heartbeat",
                        headers={"X-Laterbox-Install-Id": "guest-install-1"},
                        json={"session_id": guest_sid, "reported_duration_ms": 200_000},
                    )
                    self.assertEqual(hb2.status_code, 200, hb2.text)
                    body = hb2.json()
                    self.assertNotEqual(body["duration_ms"], 200_000)
                    self.assertEqual(body["duration_source"], "fallback_default")
            finally:
                set_watch_party_repository_for_testing(None)
                db.close()

    def test_segments_episode_bounds_checks_episode_count_and_ai_allows_movies_tv_route(self) -> None:
        ok, reason = _verify_mapping(
            subject_id="s1",
            imdb_id="tt1234567",
            media_type="tv",
            season=1,
            episode=99,
            details={"seasons": [{"season": 1, "episode_count": 10}]},
            season_metadata_resolver=lambda *a, **kw: {},
        )
        self.assertFalse(ok)
        self.assertIn("exceeds", reason)
        self.assertIn("settings/movies_tv", ai_orchestrator._ALLOWED_SETTINGS_ROUTES)


if __name__ == "__main__":
    unittest.main()
