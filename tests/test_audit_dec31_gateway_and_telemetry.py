"""Regression tests for Dec 31 autonomous audit fixes across Model Gateway, EI v3, Analytics, and Notifications."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel, Field

from analytics.repository import _format_overview_response
from ei.v3_composer import _GeminiHomepagePlan, _GeminiHomepagePlanCore, _GeminiRailPlan
from ei.v3_ingestion import _CatalogEnrichmentOutput
from ei.v3_models import EiV3Event, UserUnderstandingProfileV3
from ei.v3_understanding import _GeminiUserSynthesisV3, _sanitize_map, synthesize_user_understanding_v3
from gateway import (
    GatewayError,
    GatewayErrorKind,
    GatewayRequestOptions,
    GatewayRuntimeConfig,
    ModelGateway,
    TaskPriority,
    TaskRouteConfig,
)
from notifications_intel.models import NotificationEventInput
from notifications_intel.repository import (
    InMemoryNotificationsRepository,
    _build_overview_from_daily_docs,
)


class _NestedItem(BaseModel):
    id: str = Field(min_length=1)
    mediaKeys: List[str] = Field(default_factory=list)


class _StructuredContract(BaseModel):
    rails: List[_NestedItem] = Field(default_factory=list)
    surpriseMediaKey: str | None = None


class _RecordingAdapter:
    def __init__(self, handler=None) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.handler = handler

    def is_configured(self) -> bool:
        return True

    async def generate_content(self, *, model: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
        self.calls.append({"model": model, "payload": payload, "timeout_sec": timeout_sec})
        if self.handler is not None:
            return await self.handler(model, payload, timeout_sec)
        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps({"rails": [], "surpriseMediaKey": None})}]}}],
            "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 12},
        }


def test_gateway_injects_compact_json_schema_contract_into_system_instruction():
    adapter = _RecordingAdapter()
    gw = ModelGateway(adapter=adapter)
    asyncio.run(
        gw.generate_structured(
            options=GatewayRequestOptions(task="homepage_composition", priority=TaskPriority.USER_FACING),
            system_instruction="Design homepage rails.",
            contents=[{"role": "user", "parts": [{"text": "{}"}]}],
            response_schema_model=_StructuredContract,
        )
    )
    assert len(adapter.calls) == 1
    sys_text = adapter.calls[0]["payload"]["system_instruction"]["parts"][0]["text"]
    assert "Design homepage rails." in sys_text
    assert '"rails"' in sys_text
    assert '"mediaKeys"' in sys_text
    assert '"surpriseMediaKey"' in sys_text


def test_gateway_caps_schema_mismatch_fallback_cascade_to_two_models():
    async def bad_json_handler(model: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps({"rails": [{"id": ""}]})}]}}],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20},
        }

    adapter = _RecordingAdapter(handler=bad_json_handler)
    cfg = GatewayRuntimeConfig(
        maxRetriesPerModel=0,
        taskRoutes={
            "homepage_composition": TaskRouteConfig(
                primaryModel="gemini-3.5-flash-lite",
                fallbackModels=["gemini-3.8-flash", "gemini-3-flash-preview", "gemini-3.6-flash"],
                timeoutSec=12.0,
            )
        },
    )
    gw = ModelGateway(adapter=adapter, policy_loader=lambda: cfg)
    with pytest.raises(GatewayError) as exc_info:
        asyncio.run(
            gw.generate_structured(
                options=GatewayRequestOptions(task="homepage_composition", priority=TaskPriority.USER_FACING),
                contents=[{"role": "user", "parts": [{"text": "{}"}]}],
                response_schema_model=_StructuredContract,
            )
        )
    assert exc_info.value.kind == GatewayErrorKind.SCHEMA_MISMATCH
    assert [c["model"] for c in adapter.calls] == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]


def test_ei_v3_structured_models_coerce_missing_rail_id_and_overlong_fields():
    plan = _GeminiHomepagePlanCore.model_validate(
        {
            "rails": [
                {
                    "title": "Thrilling Sci-Fi Mysteries " * 10,
                    "strategy": "picked_for_you",
                    "reasoning": "A" * 400,
                    "items": [{"mediaKey": f"moviebox:movie:{i}"} for i in range(30)],
                }
            ]
            * 10,
            "surpriseMediaKey": "moviebox:movie:999",
            "surpriseReason": "B" * 300,
        }
    )
    assert len(plan.rails) == 8
    assert plan.rails[0].id
    assert len(plan.rails[0].title) <= 120
    assert len(plan.rails[0].reasoning) <= 260
    assert len(plan.rails[0].mediaKeys) == 24
    assert len(plan.surpriseReason) <= 220

    ext = _GeminiHomepagePlan.model_validate(
        {
            "rails": [_GeminiRailPlan(title="Picks", mediaKeys=["m1"]).model_dump()],
            "tonightsThreeKeys": ["a", "b", "c", "d"],
            "tonightsThreeReasons": ["r1", "r2", "r3", "r4"],
        }
    )
    assert len(ext.tonightsThreeKeys) == 3

    synth = _GeminiUserSynthesisV3.model_validate(
        {
            "summaryNarrative": "S" * 1200,
            "explorationAppetite": 1.8,
            "confidence": -0.2,
            "emergingInterests": [{"label": f"t{i}"} for i in range(20)],
        }
    )
    assert len(synth.summaryNarrative) == 900
    assert synth.explorationAppetite == 1.0
    assert synth.confidence == 0.0
    assert len(synth.emergingInterests) == 12

    enrich = _CatalogEnrichmentOutput.model_validate(
        {
            "themes": [f"t{i}" for i in range(15)],
            "briefSummary": "X" * 900,
            "confidence": 2.5,
        }
    )
    assert len(enrich.themes) == 10
    assert len(enrich.briefSummary) == 600
    assert enrich.confidence == 1.0


def test_synthesize_user_understanding_skips_event_scan_when_clean_and_fresh():
    now_ms = int(time.time() * 1000)
    clean_profile = UserUnderstandingProfileV3(
        scopeKey="user:clean",
        consentActive=True,
        dirty=False,
        dirtySignalCount=0,
        lastSynthesizedAtMs=now_ms - 60_000,
        updatedAtMs=now_ms - 60_000,
    )
    fake_repo = MagicMock()
    fake_repo.get_consent.return_value = MagicMock(cloudPersonalizationConsent=True)
    fake_repo.get_profile.return_value = clean_profile
    fake_repo.list_recent_events.side_effect = AssertionError("Should not query events for clean fresh profile")

    with patch("ei.v3_understanding.get_ei_v3_repository", return_value=fake_repo):
        prof, used_cloud = asyncio.run(synthesize_user_understanding_v3("user:clean", force_cloud=False))
    assert used_cloud is False
    assert prof.scopeKey == "user:clean"


def test_analytics_overview_reports_confirmed_ttl_for_sqlite_backend():
    now_dt = datetime(2026, 12, 31, 0, 0, 0, tzinfo=timezone.utc)
    now_ms = int(now_dt.timestamp() * 1000)
    common = dict(
        range_key="4d",
        now_dt=now_dt,
        live_active_sessions=0,
        live_active_installs=0,
        known_installs=10,
        active_installs=5,
        dau=2,
        wau=4,
        mau=8,
        total_sessions=5,
        total_events=20,
        total_raw_signals=25,
        total_screen_views=10,
        total_feature_uses=4,
        total_errors=0,
        screen_totals={},
        feature_totals={},
        error_totals={},
        perf_totals={},
        enforcement_totals={},
        version_entries={},
        missing_version_install_count=0,
        trend=[],
    )
    sqlite_unconfirmed = _format_overview_response(**common, storage_backend="sqlite")
    assert sqlite_unconfirmed["ttlPolicyConfirmed"] is False
    assert "SQLite WAL" in sqlite_unconfirmed["ttlPolicyNote"]
    assert "no completed prune run" in sqlite_unconfirmed["ttlPolicyNote"]
    assert "Retained daily aggregate" in sqlite_unconfirmed["ttlPolicyNote"]

    sqlite_stale = _format_overview_response(
        **common,
        storage_backend="sqlite",
        last_pruned_at_ms=now_ms - (72 * 60 * 60 * 1000),
    )
    assert sqlite_stale["ttlPolicyConfirmed"] is False
    assert "not currently confirmed" in sqlite_stale["ttlPolicyNote"]
    assert "Retained daily aggregate" in sqlite_stale["ttlPolicyNote"]

    sqlite_confirmed = _format_overview_response(
        **common,
        storage_backend="sqlite",
        last_pruned_at_ms=now_ms - (15 * 60 * 1000),
    )
    assert sqlite_confirmed["ttlPolicyConfirmed"] is True
    assert "SQLite WAL" in sqlite_confirmed["ttlPolicyNote"]
    assert "Expiring analytics records" in sqlite_confirmed["ttlPolicyNote"]
    assert "Retained daily aggregate" in sqlite_confirmed["ttlPolicyNote"]
    assert "2026-12-30T23:45:00Z" in sqlite_confirmed["ttlPolicyNote"]

    sqlite_future = _format_overview_response(
        **common,
        storage_backend="sqlite",
        last_pruned_at_ms=now_ms + 5 * 60 * 1000 + 1,
    )
    assert sqlite_future["ttlPolicyConfirmed"] is False
    assert "not currently confirmed" in sqlite_future["ttlPolicyNote"]

    fs_res = _format_overview_response(**common, storage_backend="firestore")
    assert fs_res["ttlPolicyConfirmed"] is False
    assert "Firestore" in fs_res["ttlPolicyNote"]
    assert "Expiring analytics records" in fs_res["ttlPolicyNote"]
    assert "Retained daily aggregate" in fs_res["ttlPolicyNote"]


def test_notifications_by_policy_version_reconciles_unversioned_and_legacy_events():
    repo = InMemoryNotificationsRepository()
    now_ms = int(datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    repo.ingest_events(
        [
            NotificationEventInput(
                eventId="evt_pv_v1_001",
                installId="inst_pv_1",
                domain="movies_tv",
                category="movies_resume",
                tier=3,
                outcome="posted",
                policyVersion="v1",
                timestampMs=now_ms,
            ),
            NotificationEventInput(
                eventId="evt_pv_none_001",
                installId="inst_pv_1",
                domain="movies_tv",
                category="movies_resume",
                tier=3,
                outcome="posted",
                policyVersion=None,
                timestampMs=now_ms,
            ),
        ],
        now_ms=now_ms,
    )
    ov = repo.get_overview(range_key="7d", now_ms=now_ms)
    by_pv = {row["policyVersion"]: row for row in ov["byPolicyVersion"]}
    assert by_pv["v1"]["postedToOs"] == 1
    assert by_pv["unspecified"]["postedToOs"] == 1
    assert sum(row["postedToOs"] for row in ov["byPolicyVersion"]) == ov["totals"]["postedToOs"]

    # Also verify reconciliation for historical daily docs where older unversioned events were omitted
    hist_ov = _build_overview_from_daily_docs(
        "7d",
        ["2026-12-30"],
        {
            "2026-12-30": {
                "posted": 10,
                "suppressed": 50,
                "policyVersions": {"v1": {"posted": 3, "suppressed": 12}},
            }
        },
        datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc),
    )
    hist_pv = {row["policyVersion"]: row for row in hist_ov["byPolicyVersion"]}
    assert hist_pv["v1"]["postedToOs"] == 3
    assert hist_pv["unspecified"]["postedToOs"] == 7
    assert hist_pv["unspecified"]["suppressed"] == 38


def test_admin_ei_overview_reaction_total_includes_dismissals():
    import ei.routes as ei_routes
    from ei.v3_repository import EiV3Repository

    repo = EiV3Repository()
    repo.record_daily_reaction_rollup("user:u1", action="explicit_like")
    repo.record_daily_reaction_rollup("user:u1", action="explicit_dislike")
    repo.record_daily_reaction_rollup("user:u1", action="dismiss")

    with (
        patch("ei.v3_repository.get_ei_v3_repository", return_value=repo),
        patch.object(ei_routes, "get_ei_repository", return_value=MagicMock(get_operational_stats=lambda: {})),
        patch.object(ei_routes, "get_model_gateway", return_value=MagicMock(get_metrics_snapshot=lambda: {})),
    ):
        payload = ei_routes.get_admin_ei_overview(refresh=1, _=MagicMock())
    counts = payload["experienceIntelligenceV3"]["reactionCounts"]
    assert counts["titleLikes"] == 1
    assert counts["titleDislikes"] == 1
    assert counts["dismissals"] == 1
    assert counts["total"] == 3


# ---------------------------------------------------------------------------
# Pass 1 Review Regression Tests (Items 1-8)
# ---------------------------------------------------------------------------


def test_gateway_enforces_wall_clock_budget_across_queue_admit_and_provider(monkeypatch):
    import gateway.service as gw_service

    # 1. Semaphore wait timeout returns clean GatewayError(TIMEOUT)
    async def _run_sem_timeout():
        adapter = _RecordingAdapter()
        cfg = GatewayRuntimeConfig(
            maxRetriesPerModel=0,
            taskRoutes={
                "homepage_composition": TaskRouteConfig(
                    primaryModel="gemini-3.5-flash-lite",
                    fallbackModels=["gemini-3.8-flash"],
                    timeoutSec=10.0,
                    maxConcurrency=1,
                )
            },
        )
        gw = ModelGateway(adapter=adapter, policy_loader=lambda: cfg)
        sem = gw._get_semaphore("task:homepage_composition", 1)
        await sem.acquire()

        real_wait_for = asyncio.wait_for
        seen_timeouts: List[float] = []

        async def fast_timeout_wait_for(coro, timeout):
            seen_timeouts.append(timeout)
            return await real_wait_for(coro, timeout=0.02)

        monkeypatch.setattr(gw_service.asyncio, "wait_for", fast_timeout_wait_for)
        try:
            with pytest.raises(GatewayError) as exc_info:
                await gw.generate_structured(
                    options=GatewayRequestOptions(task="homepage_composition", priority=TaskPriority.USER_FACING),
                    contents=[{"role": "user", "parts": [{"text": "{}"}]}],
                    response_schema_model=_StructuredContract,
                )
            assert exc_info.value.kind == GatewayErrorKind.TIMEOUT
            assert seen_timeouts and seen_timeouts[0] > 0
            assert adapter.calls == []
        finally:
            sem.release()

    asyncio.run(_run_sem_timeout())

    # 2. Slow admit_attempt consuming budget causes recomputed smaller provider timeout & wait_for cancellation
    async def _run_admit_and_provider_budget():
        provider_started = asyncio.Event()

        async def slow_handler(model: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
            provider_started.set()
            await asyncio.sleep(5.0)
            return {}

        adapter = _RecordingAdapter(handler=slow_handler)
        cfg = GatewayRuntimeConfig(
            maxRetriesPerModel=0,
            taskRoutes={
                "homepage_composition": TaskRouteConfig(
                    primaryModel="gemini-3.5-flash-lite",
                    fallbackModels=["gemini-3.8-flash"],
                    timeoutSec=10.0,
                    maxConcurrency=1,
                )
            },
        )
        gw = ModelGateway(adapter=adapter, policy_loader=lambda: cfg)

        class _FakeClock:
            def __init__(self, start: float) -> None:
                self.t = start

            def monotonic(self) -> float:
                return self.t

            def __getattr__(self, name: str) -> Any:
                return getattr(time, name)

        clock = _FakeClock(100.0)
        monkeypatch.setattr(gw_service, "time", clock)

        def slow_admit(model: str, feature: str, *, background: bool) -> bool:
            # Consume 18s of the 22s wall budget during usage admission
            clock.t += 18.0
            return True

        monkeypatch.setattr(gw, "admit_attempt", slow_admit)

        real_wait_for = asyncio.wait_for
        wait_timeouts: List[float] = []

        async def tracking_wait_for(coro, timeout):
            wait_timeouts.append(timeout)
            # Shorten only the actual asyncio sleep wait for the provider call
            if provider_started.is_set() or (timeout is not None and timeout <= 5.0):
                clock.t += 4.5
                return await real_wait_for(coro, timeout=0.02)
            return await real_wait_for(coro, timeout=timeout)

        monkeypatch.setattr(gw_service.asyncio, "wait_for", tracking_wait_for)
        with pytest.raises(GatewayError) as exc_info:
            await gw.generate_structured(
                options=GatewayRequestOptions(task="homepage_composition", priority=TaskPriority.USER_FACING),
                contents=[{"role": "user", "parts": [{"text": "{}"}]}],
                response_schema_model=_StructuredContract,
            )
        assert exc_info.value.kind == GatewayErrorKind.TIMEOUT
        assert len(adapter.calls) == 1
        # Recomputed timeout after 18s spent in admit_attempt must be ~4.0s (< route timeoutSec=10.0s)
        assert adapter.calls[0]["timeout_sec"] == pytest.approx(4.0, abs=0.1)
        assert gw._model_failures.get(adapter.calls[0]["model"], 0) == 0
        # Semaphore must be released even after timeout
        sem = gw._get_semaphore("task:homepage_composition", 1)
        assert not sem.locked()

    asyncio.run(_run_admit_and_provider_budget())


def test_gateway_counts_adapter_raised_schema_mismatch_toward_cap():
    async def adapter_schema_err_handler(model: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
        raise GatewayError(
            GatewayErrorKind.SCHEMA_MISMATCH,
            "Upstream returned malformed JSON response.",
            retryable=False,
            model=model,
            provider="google_gemini",
        )

    adapter = _RecordingAdapter(handler=adapter_schema_err_handler)
    cfg = GatewayRuntimeConfig(
        maxRetriesPerModel=0,
        taskRoutes={
            "homepage_composition": TaskRouteConfig(
                primaryModel="gemini-3.5-flash-lite",
                fallbackModels=["gemini-3.8-flash", "gemini-3-flash-preview", "gemini-3.6-flash"],
                timeoutSec=12.0,
            )
        },
    )
    gw = ModelGateway(adapter=adapter, policy_loader=lambda: cfg)
    with pytest.raises(GatewayError) as exc_info:
        asyncio.run(
            gw.generate_structured(
                options=GatewayRequestOptions(task="homepage_composition", priority=TaskPriority.USER_FACING),
                contents=[{"role": "user", "parts": [{"text": "{}"}]}],
                response_schema_model=_StructuredContract,
            )
        )
    assert exc_info.value.kind == GatewayErrorKind.SCHEMA_MISMATCH
    assert [c["model"] for c in adapter.calls] == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]


def test_gateway_mixed_adapter_and_validation_schema_mismatch_capped_at_two():
    async def mixed_handler(model: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
        if model == "gemini-3.5-flash-lite":
            raise GatewayError(
                GatewayErrorKind.SCHEMA_MISMATCH,
                "Malformed JSON body.",
                retryable=False,
                model=model,
                provider="google_gemini",
            )
        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps({"rails": [{"id": ""}]})}]}}],
            "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 10},
        }

    adapter = _RecordingAdapter(handler=mixed_handler)
    cfg = GatewayRuntimeConfig(
        maxRetriesPerModel=0,
        taskRoutes={
            "homepage_composition": TaskRouteConfig(
                primaryModel="gemini-3.5-flash-lite",
                fallbackModels=["gemini-3.8-flash", "gemini-3-flash-preview", "gemini-3.6-flash"],
                timeoutSec=12.0,
            )
        },
    )
    gw = ModelGateway(adapter=adapter, policy_loader=lambda: cfg)
    with pytest.raises(GatewayError) as exc_info:
        asyncio.run(
            gw.generate_structured(
                options=GatewayRequestOptions(task="homepage_composition", priority=TaskPriority.USER_FACING),
                contents=[{"role": "user", "parts": [{"text": "{}"}]}],
                response_schema_model=_StructuredContract,
            )
        )
    assert exc_info.value.kind == GatewayErrorKind.SCHEMA_MISMATCH
    assert [c["model"] for c in adapter.calls] == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]


def test_ei_v3_cross_worker_dirty_profile_persistence_and_clean_shortcut(tmp_path):
    from ei.v3_repository import EiV3Repository
    from storage.sqlite_firestore import SqliteFirestoreClient

    db = SqliteFirestoreClient(str(tmp_path / "ei_workers.db"))
    try:
        worker_a = EiV3Repository(db_override=db, prefix="test_ei")
        worker_b = EiV3Repository(db_override=db, prefix="test_ei")
        scope = "user:cross_worker"
        now_ms = int(time.time() * 1000)

        clean_prof = UserUnderstandingProfileV3(
            scopeKey=scope,
            consentActive=True,
            dirty=False,
            dirtySignalCount=0,
            lastSignalAtMs=now_ms - 120_000,
            lastSynthesizedAtMs=now_ms - 60_000,
            updatedAtMs=now_ms - 60_000,
        )
        worker_a.save_profile(scope, clean_prof)
        # Warm Worker B's local cache with the clean profile before Worker A ingests an event
        cached_b = worker_b.get_profile(scope)
        assert cached_b is not None and cached_b.dirty is False

        ev = EiV3Event(
            eventId="evt_cross_worker_001",
            signalType="TITLE_LIKE",
            targetKey="moviebox:movie:42",
            createdAtMs=now_ms - 1_000,
        )
        accepted, _, _, _, prof_a = worker_a.ingest_events(scope, [ev])
        assert accepted == ["evt_cross_worker_001"]
        assert prof_a.dirty is True
        assert prof_a.dirtySignalCount == 1

        # Durable profile in DB MUST be dirty (not skipped by in-place cache mutation)
        durable = worker_b.get_profile(scope, bypass_cache=True)
        assert durable is not None
        assert durable.dirty is True
        assert durable.dirtySignalCount == 1

        # Worker B running synthesis with a warm clean cache MUST bypass shortcut and scan events
        scanned: List[int] = []
        orig_list = worker_b.list_recent_events

        def spy_list_recent(sk: str, limit: int = 120):
            res = orig_list(sk, limit=limit)
            scanned.append(len(res))
            return res

        worker_b.list_recent_events = spy_list_recent  # type: ignore[method-assign]
        with patch("ei.v3_understanding.get_ei_v3_repository", return_value=worker_b):
            gw_mock = MagicMock()
            gw_mock.get_policy.return_value = MagicMock(
                globalPaused=True,
                eiV3Enabled=True,
                userUnderstandingRefreshIntervalSec=3600,
            )
            with patch("ei.v3_understanding.get_model_gateway", return_value=gw_mock):
                asyncio.run(synthesize_user_understanding_v3(scope, force_cloud=False))
        assert scanned and scanned[0] >= 1

        # A clean profile whose lastSignalAtMs > lastSynthesizedAtMs must NOT take the shortcut
        skewed_repo = MagicMock()
        skewed_repo.get_consent.return_value = MagicMock(cloudPersonalizationConsent=True)
        skewed_repo.get_profile.return_value = UserUnderstandingProfileV3(
            scopeKey="user:skew",
            consentActive=True,
            dirty=False,
            dirtySignalCount=0,
            lastSignalAtMs=now_ms - 5_000,
            lastSynthesizedAtMs=now_ms - 60_000,
            updatedAtMs=now_ms - 60_000,
        )
        skewed_repo.list_recent_events.return_value = []
        skewed_repo.save_profile.side_effect = lambda sk, p: p
        with patch("ei.v3_understanding.get_ei_v3_repository", return_value=skewed_repo):
            gw_mock = MagicMock()
            gw_mock.get_policy.return_value = MagicMock(
                globalPaused=True,
                eiV3Enabled=True,
                userUnderstandingRefreshIntervalSec=3600,
            )
            with patch("ei.v3_understanding.get_model_gateway", return_value=gw_mock):
                asyncio.run(synthesize_user_understanding_v3("user:skew", force_cloud=False))
        skewed_repo.list_recent_events.assert_called_once()
    finally:
        db.close()


def test_composer_plan_preserves_positional_reason_alignment():
    plan = _GeminiHomepagePlan.model_validate(
        {
            "rails": [_GeminiRailPlan(title="Picks", mediaKeys=["m1"]).model_dump()],
            "tonightsThreeKeys": ["A", "B", "C"],
            "tonightsThreeReasons": [None, "Reason for B", None],
            "tonightsBackupKeys": [None, "X", "X", "Y"],
            "tonightsBackupReasons": ["Dropped", "Reason for X", "Dup X", "Reason for Y"],
        }
    )
    assert plan.tonightsThreeKeys == ["A", "B", "C"]
    assert plan.tonightsThreeReasons == ["", "Reason for B", ""]
    assert plan.tonightsBackupKeys == ["X", "Y"]
    assert plan.tonightsBackupReasons == ["Reason for X", "Reason for Y"]


def test_gateway_schema_contract_handles_freeform_dicts_and_typed_inferred_facets():
    from ei.user_understanding import _CloudProfileSynthesisOutput
    from gateway.service import _build_compact_json_schema_contract

    class _FreeformModel(BaseModel):
        items: List[Dict[str, Any]] = Field(default_factory=list)
        label: str = ""

    freeform_contract = _build_compact_json_schema_contract(_FreeformModel)
    assert "[{}]" not in freeform_contract
    assert '"<object>"' in freeform_contract
    assert "matching these exact keys and types" not in freeform_contract
    assert "inner keys specified in the prompt" in freeform_contract

    synth_contract = _build_compact_json_schema_contract(_CloudProfileSynthesisOutput)
    assert '"inferredFacets":[{"facetKey"' in synth_contract
    synth_shape = json.loads(synth_contract.split(": ", 1)[1])
    assert synth_shape["inferredFacets"][0]["sourceEventIds"] == ["string"]
    assert synth_shape["inferredFacets"][0]["confidence"] == "number"

    homepage_contract = _build_compact_json_schema_contract(_GeminiHomepagePlan)
    homepage_shape = json.loads(homepage_contract.split(": ", 1)[1])
    assert homepage_shape["rails"][0]["anchorMediaKey"] == "string | null"
    assert homepage_shape["rails"][0]["mediaKeys"] == ["string"]

    parsed = _CloudProfileSynthesisOutput.model_validate(
        {
            "inferredFacets": [
                {
                    "facetKey": "slow_burn",
                    "facetType": "PACING_PREFERENCE",
                    "surfaceScope": "MOVIES",
                    "displayLabel": "Slow burn",
                    "score": 1.2,
                    "confidence": 0.8,
                    "evidenceSummary": "Watched slow-burn thrillers.",
                    "sourceEventIds": ["ev1"],
                }
            ]
        }
    )
    assert len(parsed.inferredFacets) == 1
    assert parsed.inferredFacets[0].facetKey == "slow_burn"


def test_non_finite_confidence_defaults_instead_of_clamping_to_max():
    synth = _GeminiUserSynthesisV3.model_validate(
        {
            "explorationAppetite": float("inf"),
            "confidence": float("nan"),
            "sessionIntentConfidence": float("-inf"),
        }
    )
    assert synth.explorationAppetite == 0.5
    assert synth.confidence == 0.65
    assert synth.sessionIntentConfidence == 0.4

    assert _sanitize_map({"good": 1.5, "nan_k": float("nan"), "inf_k": float("inf")}) == {"good": 1.5}

    enrich_nan = _CatalogEnrichmentOutput.model_validate({"confidence": float("nan")})
    enrich_inf = _CatalogEnrichmentOutput.model_validate({"confidence": float("inf")})
    enrich_ninf = _CatalogEnrichmentOutput.model_validate({"confidence": float("-inf")})
    assert enrich_nan.confidence == 0.75
    assert enrich_inf.confidence == 0.75
    assert enrich_ninf.confidence == 0.75


def test_notifications_missing_policy_version_does_not_collide_with_explicit_unspecified():
    from pydantic import ValidationError

    from notifications_intel.repository import MISSING_POLICY_VERSION_KEY

    now_ms = int(datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    with pytest.raises(ValidationError):
        NotificationEventInput(
            eventId="evt_pv_bad_sentinel",
            installId="inst_pv_1",
            domain="movies_tv",
            category="movies_resume",
            tier=3,
            outcome="posted",
            policyVersion=MISSING_POLICY_VERSION_KEY,
            timestampMs=now_ms,
        )

    repo = InMemoryNotificationsRepository()
    repo.ingest_events(
        [
            NotificationEventInput(
                eventId="evt_pv_explicit_unspec",
                installId="inst_pv_1",
                domain="movies_tv",
                category="movies_resume",
                tier=3,
                outcome="posted",
                policyVersion="unspecified",
                timestampMs=now_ms,
            ),
            NotificationEventInput(
                eventId="evt_pv_missing_1",
                installId="inst_pv_1",
                domain="movies_tv",
                category="movies_resume",
                tier=3,
                outcome="posted",
                policyVersion=None,
                timestampMs=now_ms,
            ),
            NotificationEventInput(
                eventId="evt_pv_missing_2",
                installId="inst_pv_1",
                domain="movies_tv",
                category="movies_resume",
                tier=3,
                outcome="posted",
                policyVersion=None,
                timestampMs=now_ms,
            ),
        ],
        now_ms=now_ms,
    )
    ov = repo.get_overview(range_key="7d", now_ms=now_ms)
    rows = ov["byPolicyVersion"]
    explicit_rows = [r for r in rows if r["policyVersion"] == "unspecified" and r["policyVersionSpecified"] is True]
    missing_rows = [r for r in rows if r["policyVersion"] == "unspecified" and r["policyVersionSpecified"] is False]
    assert len(explicit_rows) == 1
    assert len(missing_rows) == 1
    assert explicit_rows[0]["postedToOs"] == 1
    assert missing_rows[0]["postedToOs"] == 2
    assert sum(r["postedToOs"] for r in rows) == 3


def test_gateway_schema_contract_stops_recursive_refs_without_hiding_siblings():
    from gateway.service import _summarize_json_schema_node

    ref = {"$ref": "#/$defs/Node"}
    defs = {
        "Node": {
            "type": "object",
            "properties": {"label": {"type": "string"}, "child": ref},
        },
    }
    summary = _summarize_json_schema_node(
        {"type": "object", "properties": {"left": ref, "right": ref}},
        defs,
    )
    assert summary == {
        "left": {"label": "string", "child": "any"},
        "right": {"label": "string", "child": "any"},
    }


@pytest.mark.parametrize("delete_document", [True, False], ids=["deleted-document", "missing-profile"])
def test_ei_v3_missing_profile_evicts_warm_cache_and_scans_events(tmp_path, delete_document):
    from ei.v3_repository import EiV3Repository
    from storage.sqlite_firestore import SqliteFirestoreClient

    db = SqliteFirestoreClient(str(tmp_path / "ei_missing_profile.db"))
    try:
        writer = EiV3Repository(db_override=db, prefix="test_ei")
        reader = EiV3Repository(db_override=db, prefix="test_ei")
        scope = "user:missing_profile"
        now_ms = int(time.time() * 1000)
        profile = writer.save_profile(
            scope,
            UserUnderstandingProfileV3(
                scopeKey=scope,
                dirty=False,
                lastSynthesizedAtMs=now_ms,
                updatedAtMs=now_ms,
                summaryNarrative="Previously cached profile",
            ),
        )
        assert reader.get_profile(scope) == profile
        assert scope in reader._persisted_profile_dumps

        user_doc = writer._user_doc(db, scope)
        if delete_document:
            user_doc.delete()
        else:
            user_doc.set({"scopeKey": scope})
        assert reader.get_profile(scope) == profile

        gateway = MagicMock()
        gateway.get_policy.return_value = GatewayRuntimeConfig(
            globalPaused=True, userUnderstandingRefreshIntervalSec=3600,
        )
        with (
            patch("ei.v3_understanding.get_ei_v3_repository", return_value=reader),
            patch("ei.v3_understanding.get_model_gateway", return_value=gateway),
            patch.object(reader, "list_recent_events", wraps=reader.list_recent_events) as scan,
            patch.object(reader, "save_profile", side_effect=lambda _, updated: updated),
        ):
            updated, used_cloud = asyncio.run(synthesize_user_understanding_v3(scope))
        scan.assert_called_once_with(scope, limit=120, bypass_cache=True)
        assert used_cloud is False
        assert updated.summaryNarrative == ""
        assert reader.get_profile(scope, bypass_cache=True) is None
        assert scope not in reader._profiles_by_scope
        assert scope not in reader._persisted_profile_dumps
    finally:
        db.close()


def test_ei_v3_synthesis_ignores_non_finite_emerging_and_regional_scores():
    from ei.v3_models import EvaluationMetricsV3, RegionalPreferenceEntryV3

    scope = "user:finite_v3_scores"
    observed = RegionalPreferenceEntryV3(weight=2.0, evidenceCount=1, provenance=["watch"])
    repo = MagicMock()
    repo.get_consent.return_value.cloudPersonalizationConsent = True
    repo.get_profile.return_value = UserUnderstandingProfileV3(
        scopeKey=scope,
        originalLanguagePreferences={"en": observed, "fr": observed, "es": observed},
    )
    repo.list_recent_events.return_value = []
    repo.get_evaluation_metrics.return_value = EvaluationMetricsV3()
    repo.save_profile.side_effect = lambda _, profile: profile
    gateway = MagicMock()
    gateway.get_policy.return_value = GatewayRuntimeConfig()
    gateway.make_cache_key.return_value = "test_user_synthesis_v3"
    gateway.generate_structured = AsyncMock(return_value=MagicMock(
        model="gemini-test",
        fallbackUsed=False,
        parsedJson={
            "emergingInterests": [
                {"label": "Mystery", "strength": float("nan"), "confidence": float("inf")},
                {"label": "Drama", "strength": float("-inf"), "confidence": 0.8},
            ],
            "originalLanguagePreferences": {"en": float("inf"), "fr": float("nan"), "es": 3.0},
        },
    ))
    with (
        patch("ei.v3_understanding.get_ei_v3_repository", return_value=repo),
        patch("ei.v3_understanding.get_model_gateway", return_value=gateway),
    ):
        updated, used_cloud = asyncio.run(synthesize_user_understanding_v3(scope, force_cloud=True))
    assert used_cloud is True
    assert [(item.strength, item.confidence) for item in updated.emergingInterests] == [(0.5, 0.5), (0.5, 0.8)]
    assert updated.originalLanguagePreferences["en"] == observed
    assert updated.originalLanguagePreferences["fr"] == observed
    assert updated.originalLanguagePreferences["es"].weight == pytest.approx(2.3)


def test_cloud_profile_synthesis_ignores_non_finite_facet_and_map_scores():
    from ei.models import EiSignalEvent
    from ei.user_understanding import _InferredFacetOutput, synthesize_user_understanding

    facet = _InferredFacetOutput.model_validate({"score": float("nan"), "confidence": float("inf")})
    assert (facet.score, facet.confidence) == (0.5, 0.55)

    repo = MagicMock()
    repo.get_profile.return_value = None
    repo.list_recent_signals.return_value = [
        EiSignalEvent(eventId=event_id, signalType="TITLE_LIKE", createdAtMs=0)
        for event_id in ("event1", "event2")
    ]
    repo.save_profile.side_effect = lambda _, profile: profile
    gateway = MagicMock()
    gateway.get_policy.return_value = GatewayRuntimeConfig()
    gateway.make_cache_key.return_value = "test_user_synthesis"
    gateway.generate_structured = AsyncMock(return_value=MagicMock(
        model="gemini-test",
        parsedJson={
            "narrativePreferences": {"drama": 1.5, "invalid": float("nan"), "overflow": float("inf")},
            "inferredFacets": [{"facetKey": "drama", "score": float("-inf"), "confidence": float("nan")}],
        },
    ))
    with (
        patch("ei.user_understanding.get_ei_repository", return_value=repo),
        patch("ei.user_understanding.get_model_gateway", return_value=gateway),
    ):
        updated, used_cloud = asyncio.run(synthesize_user_understanding("user:finite_facet_scores"))
    assert used_cloud is True
    assert updated.narrativePreferences == {"drama": 1.5}
    assert [(facet.score, facet.confidence) for facet in updated.facets] == [(0.5, 0.55)]


def test_composer_plan_accepts_explicit_null_keys_and_reasons():
    plan = _GeminiHomepagePlan.model_validate({
        "tonightsThreeKeys": ["A", None, "A", "B"],
        "tonightsThreeReasons": None,
        "tonightsBackupKeys": None,
        "tonightsBackupReasons": None,
    })
    assert plan.tonightsThreeKeys == ["A", "B"]
    assert plan.tonightsThreeReasons == ["", ""]
    assert plan.tonightsBackupKeys == plan.tonightsBackupReasons == []

    plan = _GeminiHomepagePlan.model_validate({
        "tonightsThreeKeys": None,
        "tonightsBackupReasons": None,
    })
    assert plan.tonightsThreeKeys == plan.tonightsThreeReasons == []
    assert plan.tonightsBackupKeys == plan.tonightsBackupReasons == []


@pytest.mark.parametrize(
    ("prune_offset_ms", "confirmed"),
    [(None, False), (-48 * 60 * 60 * 1000 - 1, False), (-48 * 60 * 60 * 1000, True),
     (5 * 60 * 1000, True), (5 * 60 * 1000 + 1, False)],
    ids=["no-prune", "stale", "recent", "clock-skew-tolerated", "future-skewed"],
)
def test_watch_retention_overview_requires_recent_sqlite_prune(tmp_path, monkeypatch, prune_offset_ms, confirmed):
    from analytics.repository import FirestoreAnalyticsRepository
    from storage.sqlite_firestore import SqliteFirestoreClient

    now_ms = int(datetime(2026, 12, 31, tzinfo=timezone.utc).timestamp() * 1000)
    last_pruned_at_ms = now_ms + prune_offset_ms if prune_offset_ms is not None else None
    monkeypatch.setenv("LATERBOX_DATA_BACKEND", "sqlite")
    db = SqliteFirestoreClient(str(tmp_path / "watch_retention.db"))
    try:
        repo = FirestoreAnalyticsRepository(prefix="test_analytics")
        monkeypatch.setattr(repo, "_db", lambda: db)
        if last_pruned_at_ms is not None:
            db.prune_expired_docs(now_ms=last_pruned_at_ms, force=True)
        data_quality = repo.get_watch_retention_overview(now_ms=now_ms)["dataQuality"]
        assert data_quality["storageBackend"] == "sqlite"
        assert data_quality["lastPrunedAtMs"] == last_pruned_at_ms
        assert data_quality["ttlPolicyConfirmed"] is confirmed
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Pass 3 Review Regression Tests (Findings 1-6)
# ---------------------------------------------------------------------------


def test_ei_v3_synthesis_bypasses_stale_cross_worker_event_cache(tmp_path):
    from ei.v3_repository import EiV3Repository
    from storage.sqlite_firestore import SqliteFirestoreClient

    db = SqliteFirestoreClient(str(tmp_path / "ei_stale_events.db"))
    try:
        worker_a = EiV3Repository(db_override=db, prefix="test_ei")
        worker_b = EiV3Repository(db_override=db, prefix="test_ei")
        scope = "user:stale_ev_cache"
        t0 = int(time.time() * 1000) - 60_000

        # Worker A ingests e1 and Worker B warms BOTH profile cache and recent-events cache with [e1]
        e1 = EiV3Event(eventId="evt_stale_1", signalType="TITLE_LIKE", targetKey="moviebox:movie:1", topics=["sci-fi"], createdAtMs=t0)
        worker_a.ingest_events(scope, [e1])
        cached_events_b = worker_b.list_recent_events(scope, limit=120)
        assert [e.eventId for e in cached_events_b] == ["evt_stale_1"]
        _ = worker_b.get_profile(scope)

        # Worker A ingests e2 — invalidates Worker A's caches, NOT Worker B's _recent_events_cache
        e2 = EiV3Event(eventId="evt_stale_2", signalType="TITLE_LIKE", targetKey="moviebox:movie:2", topics=["thriller"], createdAtMs=t0 + 5_000)
        worker_a.ingest_events(scope, [e2])

        seen_event_ids: List[str] = []

        async def fake_gen_structured(**kwargs):
            contents_text = kwargs["contents"][0]["parts"][0]["text"]
            payload = json.loads(contents_text)
            seen_event_ids.extend(s["id"] for s in payload.get("recentSignals", []))
            return MagicMock(
                model="gemini-test",
                fallbackUsed=False,
                parsedJson={"summaryNarrative": "Likes sci-fi and thrillers", "confidence": 0.8},
            )

        gateway = MagicMock()
        gateway.get_policy.return_value = GatewayRuntimeConfig(userUnderstandingMinSignalsForRefresh=1)
        gateway.make_cache_key.return_value = "test_stale_ev_cache"
        gateway.generate_structured = AsyncMock(side_effect=fake_gen_structured)

        with (
            patch("ei.v3_understanding.get_ei_v3_repository", return_value=worker_b),
            patch("ei.v3_understanding.get_model_gateway", return_value=gateway),
        ):
            saved, used_cloud = asyncio.run(synthesize_user_understanding_v3(scope, force_cloud=False))

        assert used_cloud is True
        assert saved.dirty is False
        assert "evt_stale_1" in seen_event_ids
        assert "evt_stale_2" in seen_event_ids
    finally:
        db.close()


def test_ei_v3_synthesis_preserves_concurrent_signals_and_dirty_state(tmp_path):
    from ei.v3_repository import EiV3Repository
    from storage.sqlite_firestore import SqliteFirestoreClient

    db = SqliteFirestoreClient(str(tmp_path / "ei_concurrent_synth.db"))
    try:
        worker_a = EiV3Repository(db_override=db, prefix="test_ei")
        worker_b = EiV3Repository(db_override=db, prefix="test_ei")
        scope = "user:concurrent_synth"
        t0 = int(time.time() * 1000) - 30_000

        worker_a.ingest_events(
            scope,
            [
                EiV3Event(eventId="evt_cs_1", signalType="TITLE_LIKE", targetKey="m:1", topics=["drama"], createdAtMs=t0),
                EiV3Event(eventId="evt_cs_2", signalType="TITLE_LIKE", targetKey="m:2", topics=["noir"], createdAtMs=t0 + 1_000),
            ],
        )

        async def racing_gemini(**kwargs):
            # Simulate Worker A ingesting a brand-new event while Gemini is running on Worker B
            worker_a.ingest_events(
                scope,
                [EiV3Event(eventId="evt_cs_3", signalType="TITLE_LIKE", targetKey="m:3", topics=["mystery"], createdAtMs=t0 + 10_000)],
            )
            return MagicMock(
                model="gemini-test",
                fallbackUsed=False,
                parsedJson={"summaryNarrative": "Synthesized drama and noir", "confidence": 0.78},
            )

        gateway = MagicMock()
        gateway.get_policy.return_value = GatewayRuntimeConfig(userUnderstandingMinSignalsForRefresh=1)
        gateway.make_cache_key.return_value = "test_concurrent_synth"
        gateway.generate_structured = AsyncMock(side_effect=racing_gemini)

        with (
            patch("ei.v3_understanding.get_ei_v3_repository", return_value=worker_b),
            patch("ei.v3_understanding.get_model_gateway", return_value=gateway),
        ):
            saved, used_cloud = asyncio.run(synthesize_user_understanding_v3(scope, force_cloud=True))

        assert used_cloud is True
        assert saved.summaryNarrative == "Synthesized drama and noir"
        assert saved.dirty is True
        assert saved.dirtySignalCount == 1
        assert saved.lastSignalAtMs == t0 + 10_000
        assert saved.totalSignalsProcessed >= 3

        durable = worker_a.get_profile(scope, bypass_cache=True)
        assert durable is not None
        assert durable.dirty is True
        assert durable.dirtySignalCount == 1
        assert durable.lastSignalAtMs == t0 + 10_000

        # Also verify concurrent feedback dirtying (updatedAtMs newer, dirty=True) is preserved
        now_ms = int(time.time() * 1000)

        async def racing_feedback(**kwargs):
            cur = worker_a.get_profile(scope, bypass_cache=True)
            assert cur is not None
            cur.dirty = True
            cur.updatedAtMs = now_ms + 5_000
            worker_a.save_profile(scope, cur, force_persist=True)
            return MagicMock(
                model="gemini-test",
                fallbackUsed=False,
                parsedJson={"summaryNarrative": "Re-synthesized", "confidence": 0.8},
            )

        gateway.generate_structured = AsyncMock(side_effect=racing_feedback)
        with (
            patch("ei.v3_understanding.get_ei_v3_repository", return_value=worker_b),
            patch("ei.v3_understanding.get_model_gateway", return_value=gateway),
        ):
            saved2, used_cloud2 = asyncio.run(synthesize_user_understanding_v3(scope, force_cloud=True))
        assert used_cloud2 is True
        assert saved2.dirty is True
        assert saved2.dirtySignalCount >= 1
    finally:
        db.close()


def test_ei_v3_synthesis_respects_cross_worker_and_concurrent_deletion_and_creates_new_users(tmp_path):
    from ei.v3_repository import EiV3Repository
    from storage.sqlite_firestore import SqliteFirestoreClient

    db = SqliteFirestoreClient(str(tmp_path / "ei_deletion_guards.db"))
    try:
        worker_a = EiV3Repository(db_override=db, prefix="test_ei")
        worker_b = EiV3Repository(db_override=db, prefix="test_ei")

        # 1. Forced refresh / dirty cached profile must revalidate against durable state after deletion on Worker A
        scope_dirty = "user:deleted_dirty"
        worker_a.save_profile(
            scope_dirty,
            UserUnderstandingProfileV3(
                scopeKey=scope_dirty,
                dirty=True,
                dirtySignalCount=2,
                summaryNarrative="Secret deleted taste profile",
            ),
        )
        warm_b = worker_b.get_profile(scope_dirty)
        assert warm_b is not None and warm_b.summaryNarrative == "Secret deleted taste profile"

        worker_a.delete_account_data(scope_dirty)
        gateway = MagicMock()
        gateway.get_policy.return_value = GatewayRuntimeConfig(globalPaused=True)
        with (
            patch("ei.v3_understanding.get_ei_v3_repository", return_value=worker_b),
            patch("ei.v3_understanding.get_model_gateway", return_value=gateway),
        ):
            res_dirty, used_cloud = asyncio.run(synthesize_user_understanding_v3(scope_dirty, force_cloud=True))
        assert used_cloud is False
        assert res_dirty.summaryNarrative == ""

        # 2. Deletion occurring WHILE Gemini is running must NOT resurrect the deleted profile
        scope_race = "user:deleted_during_gemini"
        t0 = int(time.time() * 1000) - 10_000
        worker_a.save_profile(
            scope_race,
            UserUnderstandingProfileV3(
                scopeKey=scope_race,
                dirty=True,
                dirtySignalCount=2,
                summaryNarrative="Existing before delete",
                lastSignalAtMs=t0,
                updatedAtMs=t0,
            ),
        )

        async def delete_mid_flight(**kwargs):
            worker_a.delete_account_data(scope_race)
            return MagicMock(
                model="gemini-test",
                fallbackUsed=False,
                parsedJson={"summaryNarrative": "MUST NOT RESURRECT", "confidence": 0.9},
            )

        gateway_cloud = MagicMock()
        gateway_cloud.get_policy.return_value = GatewayRuntimeConfig(userUnderstandingMinSignalsForRefresh=1)
        gateway_cloud.make_cache_key.return_value = "test_delete_race"
        gateway_cloud.generate_structured = AsyncMock(side_effect=delete_mid_flight)
        with (
            patch("ei.v3_understanding.get_ei_v3_repository", return_value=worker_b),
            patch("ei.v3_understanding.get_model_gateway", return_value=gateway_cloud),
        ):
            res_race, used_cloud_race = asyncio.run(synthesize_user_understanding_v3(scope_race, force_cloud=True))
        assert used_cloud_race is False
        assert res_race.summaryNarrative == ""
        assert worker_a.get_profile(scope_race, bypass_cache=True) is None
        assert worker_b.get_profile(scope_race, bypass_cache=True) is None

        # 3. Brand-new user with no profile doc yet STILL persists successfully
        scope_new = "user:brand_new"
        gateway_new = MagicMock()
        gateway_new.get_policy.return_value = GatewayRuntimeConfig(userUnderstandingMinSignalsForRefresh=1)
        gateway_new.make_cache_key.return_value = "test_brand_new"
        gateway_new.generate_structured = AsyncMock(
            return_value=MagicMock(
                model="gemini-test",
                fallbackUsed=False,
                parsedJson={"summaryNarrative": "New user profile", "confidence": 0.72},
            )
        )
        with (
            patch("ei.v3_understanding.get_ei_v3_repository", return_value=worker_b),
            patch("ei.v3_understanding.get_model_gateway", return_value=gateway_new),
        ):
            res_new, used_cloud_new = asyncio.run(synthesize_user_understanding_v3(scope_new, force_cloud=True))
        assert used_cloud_new is True
        assert res_new.summaryNarrative == "New user profile"
        persisted_new = worker_a.get_profile(scope_new, bypass_cache=True)
        assert persisted_new is not None and persisted_new.summaryNarrative == "New user profile"
    finally:
        db.close()


def test_ei_v3_ingest_events_atomic_commit_and_dedup_watermark_repair(tmp_path):
    from ei.repository import _safe_doc_id
    from ei.v3_repository import EiV3Repository
    from storage.sqlite_firestore import SqliteFirestoreClient

    db = SqliteFirestoreClient(str(tmp_path / "ei_ingest_repair.db"))
    try:
        worker_a = EiV3Repository(db_override=db, prefix="test_ei")
        worker_b = EiV3Repository(db_override=db, prefix="test_ei")
        scope = "user:ingest_repair"
        t0 = int(time.time() * 1000) - 60_000

        # Seed a clean durable profile with an older watermark
        worker_a.save_profile(
            scope,
            UserUnderstandingProfileV3(
                scopeKey=scope,
                dirty=False,
                dirtySignalCount=0,
                lastSignalAtMs=t0,
                lastSynthesizedAtMs=t0 + 5_000,
                updatedAtMs=t0 + 5_000,
            ),
        )

        # Simulate partial failure where event doc exists in DB while durable profile stayed clean
        stranded_ev = EiV3Event(
            eventId="evt_stranded_001",
            signalType="TITLE_LIKE",
            targetKey="moviebox:movie:77",
            createdAtMs=t0 + 10_000,
        )
        worker_a._events_col(db, scope).document(_safe_doc_id(stranded_ev.eventId)).set(
            stranded_ev.model_dump(mode="json")
        )

        # Retry same batch on Worker B: accepted == 0, deduped == 1, MUST repair durable dirty watermark
        accepted, deduped, rejected, _, prof_after = worker_b.ingest_events(scope, [stranded_ev])
        assert accepted == []
        assert deduped == ["evt_stranded_001"]
        assert rejected == []
        assert prof_after.dirty is True
        assert prof_after.dirtySignalCount >= 1
        assert prof_after.lastSignalAtMs == t0 + 10_000

        durable = worker_a.get_profile(scope, bypass_cache=True)
        assert durable is not None
        assert durable.dirty is True
        assert durable.dirtySignalCount >= 1
        assert durable.lastSignalAtMs == t0 + 10_000

        # Normal atomic ingest updates both event doc and dirty watermark together
        normal_ev = EiV3Event(
            eventId="evt_atomic_002",
            signalType="TITLE_LIKE",
            targetKey="moviebox:movie:88",
            createdAtMs=t0 + 20_000,
        )
        acc2, ded2, _, _, prof2 = worker_a.ingest_events(scope, [normal_ev])
        assert acc2 == ["evt_atomic_002"]
        assert ded2 == []
        assert prof2.dirty is True
        assert prof2.lastSignalAtMs == t0 + 20_000
        durable2 = worker_b.get_profile(scope, bypass_cache=True)
        assert durable2 is not None and durable2.lastSignalAtMs == t0 + 20_000

        # Re-retrying the already-repaired event must NOT spuriously bump dirtySignalCount
        count_before = durable2.dirtySignalCount
        acc3, ded3, _, _, prof3 = worker_b.ingest_events(scope, [normal_ev])
        assert acc3 == []
        assert ded3 == ["evt_atomic_002"]
        assert prof3.dirtySignalCount == count_before
    finally:
        db.close()


def test_gateway_adapter_timeout_under_budget_truncation_protects_model_breaker(monkeypatch):
    import gateway.service as gw_service

    class _FakeClock:
        def __init__(self, start: float) -> None:
            self.t = start

        def monotonic(self) -> float:
            return self.t

        def __getattr__(self, name: str) -> Any:
            return getattr(time, name)

    async def _run_truncated_adapter_timeout():
        clock = _FakeClock(200.0)
        monkeypatch.setattr(gw_service, "time", clock)

        async def adapter_timeout_handler(model: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
            # Simulate httpx.TimeoutException mapped by GeminiRestAdapter to GatewayError(TIMEOUT)
            clock.t += timeout_sec
            raise GatewayError(
                GatewayErrorKind.TIMEOUT,
                f"Upstream model timed out after {timeout_sec}s.",
                retryable=True,
                model=model,
                provider="google_gemini",
            )

        adapter = _RecordingAdapter(handler=adapter_timeout_handler)
        cfg = GatewayRuntimeConfig(
            maxRetriesPerModel=2,
            taskRoutes={
                "homepage_composition": TaskRouteConfig(
                    primaryModel="gemini-3.5-flash-lite",
                    fallbackModels=["gemini-3.8-flash"],
                    timeoutSec=10.0,
                )
            },
        )
        gw = ModelGateway(adapter=adapter, policy_loader=lambda: cfg)

        def slow_admit(model: str, feature: str, *, background: bool) -> bool:
            clock.t += 18.0  # leaves 4.0s < route.timeoutSec (10.0s)
            return True

        monkeypatch.setattr(gw, "admit_attempt", slow_admit)

        with pytest.raises(GatewayError) as exc_info:
            await gw.generate_structured(
                options=GatewayRequestOptions(task="homepage_composition", priority=TaskPriority.USER_FACING),
                contents=[{"role": "user", "parts": [{"text": "{}"}]}],
                response_schema_model=_StructuredContract,
            )

        assert exc_info.value.kind == GatewayErrorKind.TIMEOUT
        assert exc_info.value.retryable is False
        assert len(adapter.calls) == 1
        assert adapter.calls[0]["timeout_sec"] == pytest.approx(4.0, abs=0.1)
        assert gw._model_failures.get("gemini-3.5-flash-lite", 0) == 0
        assert gw._model_open_until.get("gemini-3.5-flash-lite", 0.0) == 0.0

    asyncio.run(_run_truncated_adapter_timeout())

    # Contrast: full-timeout (non-truncated) adapter TIMEOUT MUST still strike model breaker
    async def _run_full_timeout():
        async def full_timeout_handler(model: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
            raise GatewayError(
                GatewayErrorKind.TIMEOUT,
                f"Upstream model timed out after {timeout_sec}s.",
                retryable=False,
                model=model,
                provider="google_gemini",
            )

        adapter = _RecordingAdapter(handler=full_timeout_handler)
        cfg = GatewayRuntimeConfig(
            maxRetriesPerModel=0,
            taskRoutes={
                "homepage_composition": TaskRouteConfig(
                    primaryModel="gemini-3.5-flash-lite",
                    fallbackModels=[],
                    timeoutSec=10.0,
                )
            },
        )
        gw = ModelGateway(adapter=adapter, policy_loader=lambda: cfg)
        with pytest.raises(GatewayError):
            await gw.generate_structured(
                options=GatewayRequestOptions(task="homepage_composition", priority=TaskPriority.USER_FACING),
                contents=[{"role": "user", "parts": [{"text": "{}"}]}],
                response_schema_model=_StructuredContract,
            )
        assert gw._model_failures.get("gemini-3.5-flash-lite", 0) == 1

    asyncio.run(_run_full_timeout())


def test_gateway_skips_same_model_retry_delay_and_continues_fallback_cascade(monkeypatch):
    import gateway.service as gw_service

    class _FakeClock:
        def __init__(self, start: float) -> None:
            self.t = start

        def monotonic(self) -> float:
            return self.t

        def __getattr__(self, name: str) -> Any:
            return getattr(time, name)

    async def _run():
        clock = _FakeClock(300.0)
        monkeypatch.setattr(gw_service, "time", clock)

        async def handler(model: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
            if model == "gemini-3.5-flash-lite":
                # Leave 3.0s remaining (< retry_after 4.0s + 1.5s, but >= 1.5s viable for fallback)
                clock.t += 19.0
                raise GatewayError(
                    GatewayErrorKind.RATE_LIMITED,
                    "Too many requests",
                    status_code=429,
                    retryable=True,
                    retry_after_sec=4.0,
                    model=model,
                    provider="google_gemini",
                )
            return {
                "candidates": [{"content": {"parts": [{"text": json.dumps({"rails": [], "surpriseMediaKey": None})}]}}],
                "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 10},
            }

        adapter = _RecordingAdapter(handler=handler)
        cfg = GatewayRuntimeConfig(
            maxRetriesPerModel=2,
            taskRoutes={
                "homepage_composition": TaskRouteConfig(
                    primaryModel="gemini-3.5-flash-lite",
                    fallbackModels=["gemini-3.8-flash"],
                    timeoutSec=10.0,
                )
            },
        )
        gw = ModelGateway(adapter=adapter, policy_loader=lambda: cfg)
        res = await gw.generate_structured(
            options=GatewayRequestOptions(task="homepage_composition", priority=TaskPriority.USER_FACING),
            contents=[{"role": "user", "parts": [{"text": "{}"}]}],
            response_schema_model=_StructuredContract,
        )
        assert res.model == "gemini-3.8-flash"
        assert res.fallbackUsed is True
        assert [c["model"] for c in adapter.calls] == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
        assert adapter.calls[1]["timeout_sec"] == pytest.approx(3.0, abs=0.1)

    asyncio.run(_run())


@pytest.mark.parametrize("durable_dirty_count", [0, 3])
def test_ei_v3_stale_fallback_preserves_newer_cloud_profile(tmp_path, durable_dirty_count):
    from ei.v3_repository import EiV3Repository
    from storage.sqlite_firestore import SqliteFirestoreClient

    db = SqliteFirestoreClient(str(tmp_path / "ei_sibling_cloud.db"))
    try:
        worker_a = EiV3Repository(db_override=db, prefix="test_ei")
        worker_b = EiV3Repository(db_override=db, prefix="test_ei")
        scope = "user:sibling_cloud"
        base = UserUnderstandingProfileV3(
            scopeKey=scope,
            summaryNarrative="Old profile",
            lastSynthesizedAtMs=1_000,
            lastSignalAtMs=2_000,
            updatedAtMs=2_000,
            totalSignalsProcessed=7,
            profileVersion=2,
            dirty=True,
            dirtySignalCount=7,
        )
        worker_b.save_profile(scope, base)
        durable = base.model_copy(update={
            "summaryNarrative": "New cloud profile",
            "longTermInterests": {"noir": 2.5},
            "lastSynthesizedAtMs": 3_000,
            "lastSignalAtMs": 4_000 if durable_dirty_count else base.lastSignalAtMs,
            "updatedAtMs": 4_000,
            "totalSignalsProcessed": 7 + durable_dirty_count,
            "profileVersion": 3,
            "dirty": bool(durable_dirty_count),
            "dirtySignalCount": durable_dirty_count,
        })
        worker_a.save_profile(scope, durable)
        candidate = base.model_copy(update={"summaryNarrative": "Stale fallback", "updatedAtMs": 5_000})

        saved = worker_b.save_profile(scope, candidate, base_profile=base)

        assert saved == durable
        assert worker_a.get_profile(scope, bypass_cache=True) == durable

        newer_candidate = candidate.model_copy(update={
            "lastSignalAtMs": 5_000,
            "totalSignalsProcessed": durable.totalSignalsProcessed + 1,
        })
        saved = worker_b.save_profile(scope, newer_candidate, base_profile=base)
        assert saved == durable.model_copy(update={
            "dirty": True,
            "dirtySignalCount": durable_dirty_count + 1,
            "lastSignalAtMs": 5_000,
            "totalSignalsProcessed": durable.totalSignalsProcessed + 1,
            "updatedAtMs": 5_000,
        })
    finally:
        db.close()


@pytest.mark.parametrize(
    ("synthesis_advanced", "durable_dirty_count", "signal_delta", "expected_dirty_count"),
    [(True, 4, 4, 4), (True, 2, 4, 4), (True, 4, 2, 4), (False, 8, 4, 4), (False, 10, 0, 3)],
)
def test_ei_v3_cloud_synthesis_counts_concurrent_signals(
    synthesis_advanced, durable_dirty_count, signal_delta, expected_dirty_count,
):
    from ei.v3_repository import EiV3Repository

    base = UserUnderstandingProfileV3(
        scopeKey="user:sibling_dirty_reset",
        lastSynthesizedAtMs=1_000,
        lastSignalAtMs=2_000,
        updatedAtMs=2_000,
        totalSignalsProcessed=7,
        dirty=True,
        dirtySignalCount=7,
    )
    durable = base.model_copy(update={
        "lastSynthesizedAtMs": 3_000 if synthesis_advanced else base.lastSynthesizedAtMs,
        "lastSignalAtMs": 4_000,
        "updatedAtMs": 4_000,
        "totalSignalsProcessed": base.totalSignalsProcessed + signal_delta,
        "dirtySignalCount": durable_dirty_count,
    })
    candidate = base.model_copy(update={
        "lastSynthesizedAtMs": 5_000,
        "updatedAtMs": 5_000,
        "dirty": False,
        "dirtySignalCount": 0,
    })

    saved = EiV3Repository._merge_synthesis_profile(candidate, durable, base_profile=base, clear_dirty=True)

    assert saved.dirty is True
    assert saved.dirtySignalCount == expected_dirty_count
    assert saved.totalSignalsProcessed == durable.totalSignalsProcessed
    assert saved.lastSignalAtMs == durable.lastSignalAtMs


@pytest.mark.parametrize("refresh_before_retry", [False, True])
def test_ei_v3_retry_after_cross_worker_deletion_persists_event(tmp_path, refresh_before_retry):
    from ei.v3_repository import EiV3Repository
    from storage.sqlite_firestore import SqliteFirestoreClient

    db = SqliteFirestoreClient(str(tmp_path / "ei_deleted_event_retry.db"))
    try:
        worker_a = EiV3Repository(db_override=db, prefix="test_ei")
        worker_b = EiV3Repository(db_override=db, prefix="test_ei")
        scope = "user:deleted_event_retry"
        now = int(time.time() * 1000)
        e1 = EiV3Event(eventId="evt_1", signalType="DETAIL_OPEN", targetKey="m:1", createdAtMs=now)
        e2 = EiV3Event(eventId="evt_2", signalType="DETAIL_OPEN", targetKey="m:2", createdAtMs=now + 1)
        worker_b.ingest_events(scope, [e1, e2])
        assert set(worker_b._events_by_scope[scope]) == {e1.eventId, e2.eventId}
        for limit in (1, 120):
            assert worker_b.list_recent_events(scope, limit=limit)

        worker_a.delete_account_data(scope)
        if refresh_before_retry:
            assert worker_b.get_profile(scope, bypass_cache=True) is None
            assert scope not in worker_b._events_by_scope
            assert all(key[0] != scope for key in worker_b._recent_events_cache)

        accepted, deduped, rejected, _, profile = worker_b.ingest_events(scope, [e1])

        assert accepted == [e1.eventId]
        assert deduped == []
        assert rejected == []
        assert profile.dirtySignalCount == profile.totalSignalsProcessed == 1
        assert profile.lastSignalAtMs == e1.createdAtMs
        assert worker_a.get_profile(scope, bypass_cache=True) == profile
        assert set(worker_b._events_by_scope[scope]) == {e1.eventId}
        assert all(key[0] != scope for key in worker_b._recent_events_cache)
        assert worker_a.list_recent_events(scope, bypass_cache=True) == [e1]
    finally:
        db.close()


@pytest.mark.parametrize("adapter_maps_timeout", [True, False])
def test_gateway_fast_timeout_with_truncated_budget_continues_cascade(monkeypatch, adapter_maps_timeout):
    import gateway.service as gw_service

    primary = "gemini-3.5-flash-lite"
    second = "gemini-3.8-flash"
    third = "gemini-3-pro"
    now = 400.0
    clock = MagicMock(wraps=time)
    clock.monotonic.side_effect = lambda: now
    monkeypatch.setattr(gw_service, "time", clock)

    async def handler(model: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
        nonlocal now
        if model == primary:
            now += 12.5
            raise GatewayError(GatewayErrorKind.SERVER_ERROR, "Upstream failure", retryable=False)
        if model == second:
            now += 0.2
            if adapter_maps_timeout:
                raise GatewayError(GatewayErrorKind.TIMEOUT, "Upstream timeout", retryable=False)
            raise TimeoutError("Upstream timeout")
        return {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]}

    adapter = _RecordingAdapter(handler=handler)
    cfg = GatewayRuntimeConfig(
        maxRetriesPerModel=0,
        taskRoutes={
            "homepage_composition": TaskRouteConfig(
                primaryModel=primary,
                fallbackModels=[second, third],
                timeoutSec=10.0,
            )
        },
    )
    gw = ModelGateway(adapter=adapter, policy_loader=lambda: cfg)
    result = asyncio.run(gw.generate_structured(
        options=GatewayRequestOptions(task="homepage_composition", priority=TaskPriority.USER_FACING),
        contents=[{"role": "user", "parts": [{"text": "{}"}]}],
        response_schema_model=_StructuredContract,
    ))

    assert result.model == third
    assert result.fallbackUsed is True
    assert result.attemptErrors == [f"{primary}:SERVER_ERROR", f"{second}:TIMEOUT"]
    assert [call["model"] for call in adapter.calls] == [primary, second, third]
    assert [call["timeout_sec"] for call in adapter.calls] == pytest.approx([10.0, 9.5, 9.3])
    assert gw._model_failures[second] == 1
