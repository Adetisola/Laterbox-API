"""Regression tests for platform audit fixes across API, analytics, gateway, config, watch party, and security."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from starlette.requests import Request

import api
import security
from ai import orchestrator as ai_orchestrator
from ai import voice_policy as ai_voice_policy
from analytics import geo as analytics_geo
from analytics.models import AnalyticsEventInput
from analytics.repository import FirestoreAnalyticsRepository, InMemoryAnalyticsRepository
from config import service as config_service
from config.models import AdminPrincipal, ConfigPayload, MaintenanceConfig
from config.repository import FirestoreConfigRepository
from config.validation import filter_config_for_client
from ei.v3_models import CatalogRecordV3, CatalogShardV3, ProviderPresenceV3
from ei.v3_repository import EiV3Repository
from gateway.adapters import classify_http_error
from gateway.models import (
    DecisionQuestionNoul,
    GatewayError,
    GatewayErrorKind,
    GatewayRequestOptions,
    GatewayRuntimeConfig,
    TaskRouteConfig,
)
from gateway.service import ModelGateway
from notifications_intel.models import NotificationEventInput
from notifications_intel.repository import (
    InMemoryNotificationsRepository,
    _build_overview_from_daily_docs,
)
from segments.resolver import _verify_mapping
from status_monitoring import checker as status_checker
from status_monitoring import repository as status_repo_mod
from status_monitoring.models import ServiceCheckResult, StatusCheckRun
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
    def test_dashboard_html_eliminates_raw_innerhtml_and_hardens_urls(self) -> None:
        resp = asyncio.run(api.dashboard())
        body = resp.body.decode("utf-8") if isinstance(resp.body, (bytes, bytearray)) else str(resp.body)
        self.assertNotIn("dropdownList.innerHTML =", body)
        self.assertNotIn("streamList.innerHTML = streams.map", body)
        self.assertNotIn("subPicker.innerHTML =", body)
        self.assertIn("function safeHttpUrl(raw)", body)
        self.assertNotIn("new URL(String(raw ?? \"\"), window.location.origin)", body)
        self.assertIn("new URL(trimmed)", body)
        self.assertIn("encodeURIComponent(subjectId)", body)
        self.assertIn("const safeCover = safeHttpUrl(detailRes.cover)", body)
        self.assertIn("playBtn.addEventListener(\"click\", () => play(s, safeUrl))", body)
        self.assertNotIn("encodeURIComponent(JSON.stringify(s))", body)
        self.assertIn("const targetUrl = safeHttpUrl(safeUrl ?? (stream && stream.url))", body)
        self.assertIn("player.src = targetUrl;", body)
        self.assertIn("const safeSub = safeHttpUrl(url);", body)
        self.assertIn("t.src = safeSub;", body)

    def test_httpx_defaults_to_http1_and_retries_only_genuine_transport_errors(self) -> None:
        with patch.dict(os.environ, {"MOVIEBOX_HTTP2": ""}, clear=False):
            engine = api.MovieBoxEngine()
            engine._prefer_httpx = True

            captured_kwargs = {}

            class _FakeHttpx:
                class Timeout:
                    def __init__(self, **kw):
                        self.kw = kw

                class Limits:
                    def __init__(self, **kw):
                        self.kw = kw

                @staticmethod
                def Client(**kw):
                    captured_kwargs.update(kw)
                    return MagicMock(is_closed=False)

            with patch.object(api, "_get_httpx", return_value=_FakeHttpx):
                engine._create_httpx_session()
            self.assertNotIn("http2", captured_kwargs)

            class FakeRemoteProtocolError(Exception):
                pass

            FakeRemoteProtocolError.__name__ = "RemoteProtocolError"

            class FakePoolTimeout(Exception):
                pass

            FakePoolTimeout.__name__ = "PoolTimeout"

            class FakeLocalProtocolError(Exception):
                pass

            FakeLocalProtocolError.__name__ = "LocalProtocolError"

            ok_resp = MagicMock(status_code=200)
            bad_sess = MagicMock(is_closed=False)
            bad_sess.get.side_effect = FakeRemoteProtocolError("server disconnected")
            good_sess = MagicMock(is_closed=False)
            good_sess.get.return_value = ok_resp

            engine._shared_httpx_client = bad_sess
            engine._last_http_reset_at = -10.0
            with patch.object(engine, "_create_session", return_value=good_sess):
                resp = engine._http_get("https://h5-api.aoneroom.com/home")
            self.assertIs(resp, ok_resp)
            self.assertEqual(bad_sess.get.call_count, 1)
            self.assertEqual(good_sess.get.call_count, 1)

            # PoolTimeout must NOT recycle or retry the shared client
            pool_sess = MagicMock(is_closed=False)
            pool_sess.get.side_effect = FakePoolTimeout("pool exhausted")
            engine._shared_httpx_client = pool_sess
            engine._last_http_reset_at = -10.0
            with self.assertRaises(FakePoolTimeout):
                engine._http_get("https://h5-api.aoneroom.com/home")
            self.assertIs(engine._shared_httpx_client, pool_sess)

            # reset_http_session(expected_client=stale) must not discard a newer shared client
            fresh_sess = MagicMock(is_closed=False)
            engine._shared_httpx_client = fresh_sess
            engine._last_http_reset_at = -10.0
            self.assertFalse(engine.reset_http_session(expected_client=pool_sess))
            self.assertIs(engine._shared_httpx_client, fresh_sess)

            # _http_post defaults retry_transient=False and skips LocalProtocolError even with retry_transient=True
            post_sess = MagicMock(is_closed=False)
            post_sess.post.side_effect = FakeRemoteProtocolError("drop")
            engine._shared_httpx_client = post_sess
            engine._last_http_reset_at = -10.0
            with self.assertRaises(FakeRemoteProtocolError):
                engine._http_post("https://h5-api.aoneroom.com/submit", json={"a": 1})
            self.assertEqual(post_sess.post.call_count, 1)

            post_sess_local = MagicMock(is_closed=False)
            post_sess_local.post.side_effect = FakeLocalProtocolError("local")
            engine._shared_httpx_client = post_sess_local
            engine._last_http_reset_at = -10.0
            with self.assertRaises(FakeLocalProtocolError):
                engine._http_post("https://h5-api.aoneroom.com/submit", json={"a": 1}, retry_transient=True)
            self.assertEqual(post_sess_local.post.call_count, 1)

    def test_status_probe_exception_dampens_once_and_escalates_on_sustained_failures(self) -> None:
        common = dict(
            analytics_overview={},
            traffic_overview={},
            maintenance_state=(False, "none"),
            catalogue_probe_fn=lambda: (False, 250, "Catalogue probe error (RemoteProtocolError).", "probe_exception", None),
            search_probe_fn=lambda: (True, 100, "ok", None),
            stream_probe_fn=lambda sid=None: ((True, 120, "ok", None), (True, 100, "ok", None)),
            firestore_probe_fn=lambda: (True, 20, "ok", None),
            auth_ready_fn=lambda: (True, "ok"),
        )
        first = status_checker.run_status_check(prev_streaks={}, **common)
        self.assertEqual(first.services["catalogue"].status, "degraded")
        self.assertTrue(first.services["catalogue"].dampened)
        self.assertTrue(first.services["catalogue"].monitoringError)
        self.assertEqual(first.services["catalogue"].failureStreak, 1)

        second = status_checker.run_status_check(prev_streaks={"catalogue": 1}, **common)
        self.assertEqual(second.services["catalogue"].status, "outage")
        self.assertFalse(second.services["catalogue"].dampened)
        self.assertEqual(second.services["catalogue"].failureStreak, 2)

    def test_catalogue_probe_handles_malformed_json_and_preserves_stronger_failure(self) -> None:
        calls = []

        class _BadJsonResp:
            status_code = 200

            def json(self):
                raise ValueError("not json")

        class _Http502Resp:
            status_code = 502

        class _FakeEngine:
            def _h5_bff_candidate_urls(self, _path: str):
                return ["https://host1.example/home", "https://host2.example/home"]

            def _host_cooldown_remaining(self, _url: str) -> float:
                return 0.0

            def _http_get(self, url: str, *, headers=None, timeout=None, retry_transient=True):
                calls.append((url, retry_transient))
                if "host1" in url:
                    return _BadJsonResp()
                raise RuntimeError("backup connection failed")

        with patch.object(api, "_get_engine", return_value=_FakeEngine()):
            ok, _lat, _msg, fcat, _sid = status_checker._default_catalogue_probe()
        self.assertFalse(ok)
        self.assertEqual(fcat, "malformed_payload")
        self.assertTrue(all(rt is False for _, rt in calls))

        class _FakeEngine502(_FakeEngine):
            def _http_get(self, url: str, *, headers=None, timeout=None, retry_transient=True):
                if "host1" in url:
                    return _Http502Resp()
                raise RuntimeError("backup connection failed")

        with patch.object(api, "_get_engine", return_value=_FakeEngine502()):
            ok2, _lat2, _msg2, fcat2, _sid2 = status_checker._default_catalogue_probe()
        self.assertFalse(ok2)
        self.assertEqual(fcat2, "http_502")

    def test_status_overview_catalog_freshness_does_not_substitute_discovered_total_and_cache_gen_guards_races(self) -> None:
        fake_ei = MagicMock()
        fake_ei.get_catalog_sync_state.return_value = SimpleNamespace(
            titlesDiscoveredTotal=9999,
            lastSuccessfulSyncAtMs=1_700_000_000_000,
            status="COMPLETED",
        )
        fake_ei.get_catalog_index_stats.return_value = SimpleNamespace(totalRecords=0)
        with patch("ei.v3_repository.get_ei_v3_repository", return_value=fake_ei):
            ov = status_repo_mod._assemble_overview_response(
                range_key="24h",
                now_ms=1_700_000_100_000,
                latest_run=None,
                slots=[],
                incidents=[],
                last_refresh_at_ms=0,
            )
        self.assertIsNone(ov["catalogFreshness"]["totalRecords"])

        # Verify _cache_gen prevents stale concurrent _read_meta from overwriting newer record_check_run
        with tempfile.TemporaryDirectory() as tmpdir:
            db = SqliteFirestoreClient(os.path.join(tmpdir, "status.db"))
            try:
                repo = status_repo_mod.FirestoreStatusRepository(prefix="testst", db_override=db)
                orig_get = repo._meta_ref(db).get
                now_ms = int(time.time() * 1000)
                run = StatusCheckRun(
                    checkedAtMs=now_ms,
                    checkedAtIso="2026-12-30T00:00:00Z",
                    overallStatus="operational",
                    services={
                        "core_api": ServiceCheckResult(
                            serviceId="core_api",
                            status="operational",
                            rawStatus="operational",
                            checkedAtMs=now_ms,
                        )
                    },
                )
                repo.record_check_run(run)
                gen_before = repo._cache_gen
                # Simulate a generation bump mid-read
                repo._cache_gen = gen_before + 1
                with repo._lock:
                    repo._cached_meta = {"sentinel": True}
                    repo._cached_meta_exp = time.monotonic() + 30.0
                # Bump inside a patched meta ref get() so _read_meta(bypass_cache=True) sees changed gen
                fake_snap = MagicMock(exists=True)
                fake_snap.to_dict.return_value = {"sentinel": False}

                def _racy_get(*a, **kw):
                    with repo._lock:
                        repo._cache_gen += 1
                    return fake_snap

                fake_ref = MagicMock()
                fake_ref.get.side_effect = _racy_get
                with patch.object(repo, "_meta_ref", return_value=fake_ref):
                    repo._read_meta(bypass_cache=True)
                self.assertEqual(repo._cached_meta, {"sentinel": True})
            finally:
                db.close()

    def test_gateway_quota_streak_resets_concurrent_burst_guard_and_continues_fallback(self) -> None:
        # 1. Gemini camelCase RPM limit is classified as RATE_LIMITED (not QUOTA_EXHAUSTED)
        rpm_err = classify_http_error(
            429,
            '{"error":{"message":"Quota exceeded for metric: GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}}',
            model="gemini-2.5-flash",
        )
        self.assertEqual(rpm_err.kind, GatewayErrorKind.RATE_LIMITED)
        self.assertTrue(rpm_err.retryable)

        rpd_err = classify_http_error(
            429,
            '{"error":{"message":"Quota exceeded for metric: GenerateRequestsPerDayPerProjectPerModel-FreeTier"}}',
            model="gemini-2.5-flash",
        )
        self.assertEqual(rpd_err.kind, GatewayErrorKind.QUOTA_EXHAUSTED)
        self.assertFalse(rpd_err.retryable)

        # 2. Concurrent 429 burst within the same open cooldown window does not escalate streak
        gw = ModelGateway()
        policy = GatewayRuntimeConfig(
            projectQuotaCooldownSec=20.0,
            disabledModels=["gemini-disabled-model"],
        )
        err = GatewayError(GatewayErrorKind.QUOTA_EXHAUSTED, "429 quota exhausted")
        gw._record_failure("gemini-2.5-flash", err, policy, task="homepage_composition")
        self.assertEqual(gw._quota_streaks["gemini-2.5-flash"], 1)
        gw._record_failure("gemini-2.5-flash", err, policy, task="homepage_composition")
        self.assertEqual(gw._quota_streaks["gemini-2.5-flash"], 1)
        self.assertEqual(gw._project_quota_open_until, 0.0)

        # 3. _record_success resets quota streak
        gw._record_success(
            task="homepage_composition",
            model="gemini-2.5-flash",
            latency_ms=50,
            input_tokens=10,
            output_tokens=10,
            cached_tokens=0,
        )
        self.assertNotIn("gemini-2.5-flash", gw._quota_streaks)

        # 4. Disabled models are excluded from openCircuits in get_metrics_snapshot
        gw._model_open_until["gemini-disabled-model"] = time.monotonic() + 300.0
        gw._policy_loader = lambda: policy
        snap = gw.get_metrics_snapshot()
        self.assertNotIn("gemini-disabled-model", snap["openCircuits"])

        # 5. Independent quotas allow all fallback models in generate_structured, decide, embed_text
        called_models: list[str] = []

        class _QuotaAdapter:
            provider_id = "google_gemini"

            def is_configured(self) -> bool:
                return True

            async def generate_content(self, *, model: str, payload, timeout_sec: float):
                called_models.append(model)
                raise GatewayError(GatewayErrorKind.QUOTA_EXHAUSTED, "daily quota", status_code=429, model=model)

            async def decide(self, *, model: str, payload, timeout_sec: float):
                called_models.append(model)
                raise GatewayError(GatewayErrorKind.QUOTA_EXHAUSTED, "daily quota", status_code=429, model=model)

            async def embed_content(self, *, model: str, payload, timeout_sec: float):
                called_models.append(model)
                raise GatewayError(GatewayErrorKind.QUOTA_EXHAUSTED, "daily quota", status_code=429, model=model)

        route3 = TaskRouteConfig(
            primaryModel="m1",
            fallbackModels=["m2", "m3"],
            timeoutSec=5.0,
        )
        gw_chain = ModelGateway(
            adapter=_QuotaAdapter(),
            policy_loader=lambda: GatewayRuntimeConfig(
                projectQuotaCooldownSec=20.0,
                maxRetriesPerModel=0,
                taskRoutes={
                    "homepage_composition": route3,
                    "decision_validation": route3,
                    "semantic_embedding": route3,
                },
            ),
        )
        with self.assertRaises(GatewayError) as cm:
            asyncio.run(
                gw_chain.generate_structured(
                    options=GatewayRequestOptions(task="homepage_composition"),
                    contents=[{"role": "user", "parts": [{"text": "hi"}]}],
                )
            )
        self.assertEqual(cm.exception.kind, GatewayErrorKind.QUOTA_EXHAUSTED)
        self.assertEqual(called_models, ["m1", "m2", "m3"])

        called_models.clear()
        gw_chain._project_quota_open_until = 0.0
        gw_chain._model_open_until.clear()
        gw_chain._quota_streaks.clear()
        with self.assertRaises(GatewayError):
            asyncio.run(
                gw_chain.decide(
                    options=GatewayRequestOptions(task="decision_validation"),
                    shared_input={"title": "Dune"},
                    questions={"fit": DecisionQuestionNoul(instructions="Good fit?")},
                )
            )
        self.assertEqual(called_models, ["m1", "m2", "m3"])

        called_models.clear()
        gw_chain._project_quota_open_until = 0.0
        gw_chain._model_open_until.clear()
        gw_chain._quota_streaks.clear()
        with self.assertRaises(GatewayError):
            asyncio.run(
                gw_chain.embed_text(
                    options=GatewayRequestOptions(task="semantic_embedding"),
                    text="sci-fi adventure",
                )
            )
        self.assertEqual(called_models, ["m1", "m2", "m3"])

    def test_watch_retention_parity_fallback_switches_unit_and_snapshot_eviction(self) -> None:
        repo = InMemoryAnalyticsRepository()
        # Keep the entire fixture on one UTC day, including runs just before midnight.
        now_ms = int(time.time() // 86400) * 86_400_000 + 43_200_000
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
                eventId="ev_switch_001",
                eventType="performance_metric",
                timestampMs=now_ms + 315_000,
                metricName="stream_fallback_switch_count",
                durationMs=3,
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
        self.assertEqual(wr["playbackQuality"]["fallbackAttempts"], 3)
        # Legacy stream_fallback_switch_count has no explicit attempt/success events -> None (N/A)
        self.assertIsNone(wr["playbackQuality"]["fallbackSuccesses"])
        fail_cats = {c["category"]: c["count"] for c in wr["playbackQuality"]["failureCategories"]}
        self.assertEqual(fail_cats.get("stream_resolution_failed"), 1)

        ov = repo.get_overview(range_key="7d", now_ms=now_ms + 320_000)
        perf_by_id = {p["id"]: p for p in ov["performanceSummary"]}
        self.assertEqual(perf_by_id["playback_rebuffer_count"]["unit"], "count")
        self.assertEqual(perf_by_id["stream_fallback_switch_count"]["unit"], "count")

        # get_recent_telemetry_window also emits unit on InMemory repository
        recent = repo.get_recent_telemetry_window(hours=2, now_ms=now_ms + 320_000)
        recent_by_id = {p["id"]: p for p in recent["performanceSummary"]}
        self.assertEqual(recent_by_id["playback_rebuffer_count"]["unit"], "count")

        # Firestore fallback branch matches InMemory/SQLite qualifiedWatch deduplication
        written_stages = {}

        class _FakeDoc:
            def __init__(self, col_name: str, doc_id: str):
                self._col = col_name
                self._id = doc_id

            def set(self, payload, merge=False):
                if self._col.endswith("_watch_retention_daily"):
                    written_stages[self._id] = payload.get("stages", {})

        class _FakeCol:
            def __init__(self, name: str):
                self._name = name

            def document(self, doc_id: str):
                return _FakeDoc(self._name, doc_id)

        class _FakeFirestoreDb:
            def collection(self, name: str):
                return _FakeCol(name)

        fs_repo = FirestoreAnalyticsRepository(prefix="testfs")
        with patch("analytics.repository._ensure_watch_rollup_tables", return_value=False), patch(
            "analytics.repository._get_fb_firestore", return_value=None
        ):
            fs_repo._persist_watch_retention_rollups(
                _FakeFirestoreDb(),
                [(events[2], now_ms + 180_000), (events[3], now_ms + 300_000)],
                now_ms + 300_000,
            )
        self.assertEqual(len(written_stages), 1)
        only_stages = next(iter(written_stages.values()))
        self.assertEqual(only_stages.get("qualifiedWatch"), 1)
        self.assertEqual(only_stages.get("meaningfulWatch"), 1)
        self.assertEqual(only_stages.get("completion"), 1)

    def test_analytics_windows_snapshot_cache_raises_earliest_on_2000_eviction(self) -> None:
        repo = FirestoreAnalyticsRepository(prefix="testlb")
        now_ms = int(time.time() * 1000)
        seed_docs = [
            {"sessionId": f"s_{i}", "endMs": now_ms - i * 1000, "startMs": now_ms - i * 1000 - 5000}
            for i in range(2000)
        ]
        orig_earliest = now_ms - 86_400_000
        repo._windows_snapshot_cache = (orig_earliest, seed_docs, 2000, time.monotonic() + 300.0)
        repo._refresh_analytics_snapshots(
            installs={},
            windows={"s_new": {"sessionId": "s_new", "endMs": now_ms + 5000, "startMs": now_ms}},
            current_ms=now_ms + 5000,
        )
        self.assertIsNotNone(repo._windows_snapshot_cache)
        new_earliest, updated_docs, count, _ = repo._windows_snapshot_cache
        self.assertEqual(len(updated_docs), 2000)
        self.assertEqual(updated_docs[0]["sessionId"], "s_new")
        self.assertEqual(count, 2000)
        self.assertEqual(new_earliest, updated_docs[-1]["endMs"] + 1)
        self.assertGreater(new_earliest, orig_earliest)

    def test_analytics_geo_rejects_spoofed_headers_from_untrusted_peer(self) -> None:
        class _FakeReader:
            def get(self, ip: str):
                if ip == "102.89.45.10":
                    return {"country": {"iso_code": "NG"}, "subdivisions": [{"names": {"en": "Lagos"}}]}
                if ip == "8.8.8.8":
                    return {"country": {"iso_code": "US"}, "subdivisions": [{"names": {"en": "California"}}]}
                return None

        with patch("analytics.geo._get_mmdb_reader", return_value=_FakeReader()):
            # Untrusted public peer spoofing cf-connecting-ip, cf-ipcountry, x-forwarded-for, x-real-ip
            ctx = analytics_geo.extract_trusted_geo_context(
                {
                    "cf-ray": "fake-ray",
                    "cf-ipcountry": "NG",
                    "cf-region-code": "LA",
                    "cf-connecting-ip": "102.89.45.10",
                    "x-forwarded-for": "102.89.45.10",
                    "x-real-ip": "102.89.45.10",
                },
                client_ip="8.8.8.8",
                peer_ip="8.8.8.8",
            )
            self.assertEqual(ctx.kind, "outside_ng")

            # Even trusted proxy ignores cf-* headers unless LATERBOX_TRUST_CLOUDFLARE_HEADERS=1 is set
            with patch.dict("os.environ", {"LATERBOX_TRUST_CLOUDFLARE_HEADERS": "0"}):
                ctx_cf_unopted = analytics_geo.extract_trusted_geo_context(
                    {
                        "cf-ray": "real-ray-123",
                        "cf-connecting-ip": "102.89.45.10",
                        "cf-ipcountry": "NG",
                        "cf-region-code": "LA",
                    },
                    client_ip="8.8.8.8",
                    peer_ip="127.0.0.1",
                )
                self.assertEqual(ctx_cf_unopted.kind, "outside_ng")

            # Trusted proxy with explicit opt-in + cf-ray + cf-connecting-ip succeeds
            with patch.dict("os.environ", {"LATERBOX_TRUST_CLOUDFLARE_HEADERS": "1"}):
                ctx_cf = analytics_geo.extract_trusted_geo_context(
                    {
                        "cf-ray": "real-ray-123",
                        "cf-connecting-ip": "102.89.45.10",
                    },
                    client_ip="127.0.0.1",
                    peer_ip="127.0.0.1",
                )
                self.assertEqual(ctx_cf.kind, "ng_state")
                self.assertEqual(ctx_cf.state_code, "NG-LA")

                # Trusted proxy WITHOUT cf-ray does NOT trust cf-connecting-ip
                ctx_no_ray = analytics_geo.extract_trusted_geo_context(
                    {"cf-connecting-ip": "102.89.45.10"},
                    client_ip="8.8.8.8",
                    peer_ip="127.0.0.1",
                )
                self.assertEqual(ctx_no_ray.kind, "outside_ng")

    def test_notifications_non_positive_fallback_and_evaluated_capability(self) -> None:
        repo = InMemoryNotificationsRepository()
        now_ms = int(time.time() * 1000)
        empty_ov = repo.get_overview(range_key="7d", now_ms=now_ms)
        self.assertTrue(empty_ov["telemetryCapabilities"]["evaluatedEmitted"])
        self.assertFalse(empty_ov["telemetryCapabilities"]["evaluatedObserved"])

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
        self.assertTrue(overview["telemetryCapabilities"]["evaluatedObserved"])

        # Legacy doc with negativeActions=2 and no nonPositiveActions must NOT be counted as positive actions
        from datetime import datetime, timezone

        now_dt = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc)
        day_str = now_dt.strftime("%Y-%m-%d")
        legacy_ov = _build_overview_from_daily_docs(
            "7d",
            [day_str],
            {
                day_str: {
                    "posted": 2,
                    "opened": 0,
                    "actioned": 2,
                    "negativeActions": 2,
                    "domains": {
                        "movies_tv": {
                            "posted": 2,
                            "opened": 0,
                            "actioned": 2,
                            "negativeActions": 2,
                        }
                    },
                }
            },
            now_dt,
        )
        movies_row = next(r for r in legacy_ov["byDomain"] if r["domain"] == "movies_tv")
        self.assertEqual(movies_row["openRate"], 0.0)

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

    def test_config_split_firebase_env_and_malformed_starts_at_fails_closed(self) -> None:
        orig_override = config_service._repo_override
        orig_cache = config_service._published_cache
        try:
            config_service._repo_override = None
            config_service._published_cache = None
            with patch.dict(
                os.environ,
                {
                    "FIREBASE_SERVICE_ACCOUNT_JSON": "",
                    "FIREBASE_CREDENTIALS_JSON": "",
                    "GOOGLE_APPLICATION_CREDENTIALS": "/tmp/fake-adc.json",
                    "FIREBASE_PROJECT_ID": "",
                    "FIREBASE_CLIENT_EMAIL": "",
                    "FIREBASE_PRIVATE_KEY": "",
                },
                clear=False,
            ):
                self.assertFalse(config_service._is_repo_configured_fast())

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
        self.assertFalse(filtered["maintenance"]["enabled"])
        self.assertEqual(filtered["maintenance"]["mode"], "none")
        self.assertFalse(filtered["maintenance"]["showBannerInNormalMode"])

    def test_security_proxy_headers_duplicate_xff_ipv4_mapped_and_hops_zero(self) -> None:
        with patch.dict(os.environ, {"VERCEL": "", "LATERBOX_TRUSTED_PROXY_HOPS": "1"}, clear=False):
            req_public = _make_request(
                client_host="8.8.8.8",
                headers=[(b"x-forwarded-for", b"1.2.3.4"), (b"x-real-ip", b"5.6.7.8")],
            )
            self.assertEqual(security.resolve_trusted_client_ip(req_public), "8.8.8.8")

            # IPv4-mapped public peer must NOT be trusted
            req_mapped_pub = _make_request(
                client_host="::ffff:8.8.8.8",
                headers=[(b"x-forwarded-for", b"1.2.3.4")],
            )
            self.assertEqual(security.resolve_trusted_client_ip(req_mapped_pub), "8.8.8.8")

            # IPv4-mapped loopback peer IS trusted, and IPv4-mapped XFF is unwrapped
            req_mapped_local = _make_request(
                client_host="::ffff:127.0.0.1",
                headers=[(b"x-forwarded-for", b"::ffff:198.51.100.42")],
            )
            self.assertEqual(security.resolve_trusted_client_ip(req_mapped_local), "198.51.100.42")

            # Duplicate X-Forwarded-For headers: rightmost header wins
            req_dup_xff = _make_request(
                client_host="172.18.0.2",
                headers=[
                    (b"x-forwarded-for", b"1.1.1.1"),
                    (b"x-forwarded-for", b"198.51.100.77"),
                ],
            )
            self.assertEqual(security.resolve_trusted_client_ip(req_dup_xff), "198.51.100.77")

            # Malformed selected XFF entry returns peer_host instead of falling through to x-real-ip
            req_bad_xff = _make_request(
                client_host="172.18.0.2",
                headers=[
                    (b"x-forwarded-for", b"198.51.100.77, not-an-ip"),
                    (b"x-real-ip", b"203.0.113.9"),
                ],
            )
            self.assertEqual(security.resolve_trusted_client_ip(req_bad_xff), "172.18.0.2")

        # LATERBOX_TRUSTED_PROXY_HOPS=0 returns canonical peer_host without consulting headers
        with patch.dict(os.environ, {"VERCEL": "", "LATERBOX_TRUSTED_PROXY_HOPS": "0"}, clear=False):
            req_zero = _make_request(
                client_host="::ffff:172.18.0.2",
                headers=[(b"x-forwarded-for", b"198.51.100.42"), (b"x-real-ip", b"203.0.113.9")],
            )
            self.assertEqual(security.resolve_trusted_client_ip(req_zero), "172.18.0.2")

        for route in [
            ("GET", "/api/movies"),
            ("GET", "/api/tv-series"),
            ("GET", "/api/browse"),
            ("GET", "/api/catalogue"),
            ("POST", "/ai/v1/chat/summarize"),
        ]:
            self.assertIn(route, security.GUEST_ALLOWED_ROUTES)

    def test_sqlite_firestore_busy_timeout_and_watch_party_rooms_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "wp_schema.db")
            # Pre-create legacy lb_watch_party_rooms missing queue_* and start_mode columns
            raw_conn = sqlite3.connect(db_path)
            raw_conn.execute(
                """
                CREATE TABLE lb_watch_party_rooms (
                    room_id TEXT PRIMARY KEY,
                    invite_token TEXT NOT NULL UNIQUE,
                    party_name TEXT NOT NULL,
                    host_identity_key TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    provider_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    season_number INTEGER,
                    episode_number INTEGER,
                    content_title TEXT NOT NULL,
                    episode_title TEXT,
                    poster_url TEXT,
                    backdrop_url TEXT,
                    release_year TEXT,
                    duration_ms INTEGER NOT NULL,
                    duration_source TEXT NOT NULL,
                    scheduled_start_at_ms INTEGER NOT NULL,
                    playback_started_at_ms INTEGER,
                    state TEXT NOT NULL,
                    passcode_hash TEXT,
                    created_at_ms INTEGER NOT NULL,
                    updated_at_ms INTEGER NOT NULL,
                    completed_at_ms INTEGER,
                    expires_at_ms INTEGER NOT NULL
                );
                """
            )
            raw_conn.commit()
            raw_conn.close()

            client = SqliteFirestoreClient(db_path)
            try:
                bt = client.execute_sql("PRAGMA busy_timeout;")[0][0]
                jm = str(client.execute_sql("PRAGMA journal_mode;")[0][0]).lower()
                self.assertEqual(bt, 15000)
                self.assertEqual(jm, "wal")
                cols = {str(r[1]) for r in client.execute_sql("PRAGMA table_info(lb_watch_party_rooms);")}
                self.assertTrue({"start_mode", "queue_json", "queue_position", "queue_revision"}.issubset(cols))
            finally:
                client.close()

    def test_watch_party_guests_cannot_override_active_host_or_sole_calibrate(self) -> None:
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
                    host_sid = create_resp.json()["my_participant"]["session_id"]

                    join1 = client.post(
                        f"/watch-party/v1/rooms/{token}/join",
                        headers={"X-Laterbox-Install-Id": "guest-install-1"},
                        json={"alias": "Guest1"},
                    )
                    join2 = client.post(
                        f"/watch-party/v1/rooms/{token}/join",
                        headers={"X-Laterbox-Install-Id": "guest-install-2"},
                        json={"alias": "Guest2"},
                    )
                    g1_sid = join1.json()["my_participant"]["session_id"]
                    g2_sid = join2.json()["my_participant"]["session_id"]

                    # Move LIVE while host is still active
                    now[0] += 15_000
                    client.post(
                        f"/watch-party/v1/rooms/{token}/heartbeat",
                        headers={"X-Laterbox-Install-Id": "host-install-1"},
                        json={"session_id": host_sid},
                    )
                    # Two colluding guests reporting 200_000ms must NOT override an active host
                    client.post(
                        f"/watch-party/v1/rooms/{token}/heartbeat",
                        headers={"X-Laterbox-Install-Id": "guest-install-1"},
                        json={"session_id": g1_sid, "reported_duration_ms": 200_000},
                    )
                    hb_collude = client.post(
                        f"/watch-party/v1/rooms/{token}/heartbeat",
                        headers={"X-Laterbox-Install-Id": "guest-install-2"},
                        json={"session_id": g2_sid, "reported_duration_ms": 200_000},
                    )
                    self.assertEqual(hb_collude.json()["duration_source"], "fallback_default")

                    # Now host and g2 go stale -> sole remaining non-host guest still cannot calibrate
                    now[0] += max(SOLE_ACTIVE_CALIBRATION_LIVE_MS, 60_000) + 10_000
                    hb1 = client.post(
                        f"/watch-party/v1/rooms/{token}/heartbeat",
                        headers={"X-Laterbox-Install-Id": "guest-install-1"},
                        json={"session_id": g1_sid, "reported_duration_ms": 200_000},
                    )
                    hb2 = client.post(
                        f"/watch-party/v1/rooms/{token}/heartbeat",
                        headers={"X-Laterbox-Install-Id": "guest-install-1"},
                        json={"session_id": g1_sid, "reported_duration_ms": 200_000},
                    )
                    self.assertNotEqual(hb2.json()["duration_ms"], 200_000)
                    self.assertEqual(hb2.json()["duration_source"], "fallback_default")
            finally:
                set_watch_party_repository_for_testing(None)
                db.close()

    def test_ei_v3_batch_resolve_and_cow_stream_outcome(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = SqliteFirestoreClient(os.path.join(tmpdir, "ei.db"))
            try:
                repo = EiV3Repository(prefix="testei", db_override=db)
                rec = CatalogRecordV3(
                    canonicalId="moviebox:m1",
                    mediaKey="moviebox:m1",
                    providerId="moviebox",
                    titleId="m1",
                    title="Dune",
                    providers={
                        "moviebox": ProviderPresenceV3(
                            providerId="moviebox",
                            providerItemId="m1",
                            mediaKey="moviebox:m1",
                        )
                    },
                )
                repo.upsert_catalog_records([rec])
                with repo._lock:
                    old_shards_ref = repo._catalog_shards
                    sid = next(s for s, sh in old_shards_ref.items() if "moviebox:m1" in sh.records)
                    old_shard = old_shards_ref[sid]
                    old_records_ref = old_shard.records

                updated = repo.record_provider_stream_outcome("moviebox", "m1", playable=True)
                self.assertIsNotNone(updated)
                with repo._lock:
                    self.assertIsNot(repo._catalog_shards, old_shards_ref)
                    self.assertIsNot(repo._catalog_shards[sid].records, old_records_ref)
                    shards_before_inv = repo._catalog_shards

                # invalidate_catalog_cache rebinds instead of mutating previous dict in place
                repo.invalidate_catalog_cache()
                self.assertGreater(len(shards_before_inv), 0)
                self.assertEqual(len(repo._catalog_shards), 0)

                # resolve_catalog_records_batch returns freshly fetched records from local dict
                resolved = repo.resolve_catalog_records_batch(["moviebox:m1"])
                self.assertIn("moviebox:m1", resolved)
                self.assertEqual(resolved["moviebox:m1"].canonicalId, "moviebox:m1")
            finally:
                db.close()

    def test_segments_episode_bounds_zero_season_bool_rejection_and_ai_voice_policy(self) -> None:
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

        # se == 0 must not fall back to truthy "season": 1 via `or`
        ok_s0, reason_s0 = _verify_mapping(
            subject_id="s0",
            imdb_id="tt1234567",
            media_type="tv",
            season=1,
            episode=1,
            details={"seasons": [{"se": 0, "season": 1, "maxEp": 3}]},
            season_metadata_resolver=lambda *a, **kw: {},
        )
        self.assertFalse(ok_s0)
        self.assertEqual(reason_s0, "season_not_in_title_metadata")

        # bool values must not match integer season 1
        ok_bool, reason_bool = _verify_mapping(
            subject_id="sb",
            imdb_id="tt1234567",
            media_type="tv",
            season=1,
            episode=1,
            details={"seasons": [{"se": True, "maxEp": True}]},
            season_metadata_resolver=lambda *a, **kw: {},
        )
        self.assertFalse(ok_bool)
        self.assertEqual(reason_bool, "season_not_in_title_metadata")

        # AI voice policy emits settings/movies_tv (not legacy settings/movies) and short_drama
        self.assertIn("settings/movies_tv", ai_orchestrator._ALLOWED_SETTINGS_ROUTES)
        self.assertIn("settings/movies", ai_orchestrator._ALLOWED_SETTINGS_ROUTES)
        self.assertIn("settings/movies_tv", ai_voice_policy.SERVER_ALLOWED_ACTION_SPEC)
        self.assertNotIn("settings/movies|", ai_voice_policy.SERVER_ALLOWED_ACTION_SPEC)
        self.assertIn("short_drama", ai_voice_policy.SERVER_ALLOWED_ACTION_SPEC)

    def test_ai_streaming_quota_429_triggers_cooldown_and_empty_completion_not_success(self) -> None:
        from gateway.service import get_model_gateway

        # 1. Empty streaming completion must emit EMPTY_RESPONSE and NOT record gateway success
        gw_empty = ModelGateway(
            policy_loader=lambda: GatewayRuntimeConfig(
                taskRoutes={
                    "assistant_reasoning": TaskRouteConfig(
                        primaryModel="m-empty",
                        fallbackModels=[],
                        timeoutSec=5.0,
                    )
                }
            )
        )

        class _EmptyResp:
            status_code = 200
            headers = {}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def aiter_lines(self):
                chunk = json.dumps({"candidates": [{"content": {"parts": []}, "finishReason": "STOP"}]})
                yield f"data: {chunk}"

        class _EmptyClient:
            def __init__(self, *a, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            def stream(self, *a, **kw):
                return _EmptyResp()

        class _FakeHttpx:
            TimeoutException = TimeoutError
            HTTPError = RuntimeError

            class Timeout:
                def __init__(self, *a, **kw):
                    pass

            AsyncClient = _EmptyClient

        req = ai_orchestrator.ChatStreamRequest(
            conversationId="conv-empty-1",
            messages=[ai_orchestrator.ChatTurnInput(role="user", text="Tell me about Dune")],
            enableWebSearch=False,
        )

        async def _run_empty():
            out = []
            async for ev in ai_orchestrator.stream_chat_events(req):
                out.append(ev)
            return "".join(out)

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=False), patch.object(
            ai_orchestrator, "_get_httpx", return_value=_FakeHttpx
        ), patch.object(
            ai_orchestrator, "_fetch_catalog_context_with_sources", return_value=("", [])
        ), patch("gateway.get_model_gateway", return_value=gw_empty):
            joined = asyncio.run(_run_empty())
        self.assertIn("EMPTY_RESPONSE", joined)
        self.assertEqual(gw_empty._daily_requests, 0)

        # 2. Quota 429 on two distinct models still permits the third fallback
        seen_urls: list[str] = []
        gw_quota = ModelGateway(
            policy_loader=lambda: GatewayRuntimeConfig(
                projectQuotaCooldownSec=20.0,
                taskRoutes={
                    "assistant_reasoning": TaskRouteConfig(
                        primaryModel="m-q1",
                        fallbackModels=["m-q2", "m-q3"],
                        timeoutSec=5.0,
                    )
                },
            )
        )

        class _Quota429Resp:
            status_code = 429
            headers = {"retry-after": "60"}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def aread(self):
                return b'{"error":{"message":"You exceeded your current quota, please check your plan and billing details"}}'

        class _QuotaClient:
            def __init__(self, *a, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            def stream(self, method, url, *a, **kw):
                seen_urls.append(url)
                return _Quota429Resp()

        class _FakeHttpxQuota(_FakeHttpx):
            AsyncClient = _QuotaClient

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=False), patch.object(
            ai_orchestrator, "_get_httpx", return_value=_FakeHttpxQuota
        ), patch.object(
            ai_orchestrator, "_fetch_catalog_context_with_sources", return_value=("", [])
        ), patch("gateway.get_model_gateway", return_value=gw_quota):
            joined_q = asyncio.run(_run_empty())
        self.assertIn("QUOTA_EXHAUSTED", joined_q)
        self.assertIn('"retryable": false', joined_q.lower())
        data_lines = [line for line in joined_q.splitlines() if line.startswith("data: ")]
        q_payload = json.loads(data_lines[-1][len("data: "):])
        self.assertEqual(q_payload["retryAfterSeconds"], 60)
        self.assertEqual(len(seen_urls), len(set(seen_urls)))
        self.assertTrue(any("m-q3:" in u for u in seen_urls))
        self.assertTrue(any("gemini-4-hydrogen:" in u for u in seen_urls))
        self.assertTrue(any("gemini-3.5-flash-lite:" in u for u in seen_urls))
        self.assertEqual(gw_quota._project_quota_open_until, 0.0)


if __name__ == "__main__":
    unittest.main()
