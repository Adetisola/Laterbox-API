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
        scan.assert_called_once_with(scope, limit=120)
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
