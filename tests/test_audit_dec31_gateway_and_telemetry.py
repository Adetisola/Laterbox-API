"""Regression tests for Dec 31 autonomous audit fixes across Model Gateway, EI v3, Analytics, and Notifications."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel, Field

from analytics.repository import _format_overview_response
from ei.v3_composer import _GeminiHomepagePlan, _GeminiHomepagePlanCore, _GeminiRailPlan
from ei.v3_ingestion import _CatalogEnrichmentOutput
from ei.v3_models import UserUnderstandingProfileV3
from ei.v3_understanding import _GeminiUserSynthesisV3, synthesize_user_understanding_v3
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
    sqlite_res = _format_overview_response(**common, storage_backend="sqlite")
    assert sqlite_res["ttlPolicyConfirmed"] is True
    assert "SQLite WAL" in sqlite_res["ttlPolicyNote"]

    fs_res = _format_overview_response(**common, storage_backend="firestore")
    assert fs_res["ttlPolicyConfirmed"] is False
    assert "Firestore" in fs_res["ttlPolicyNote"]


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
