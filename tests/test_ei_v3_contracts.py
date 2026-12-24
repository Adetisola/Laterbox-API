"""Checkpoint 1 tests for EI v3 contracts, Gemini model routing, embedding gateway, and Control Plane config."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict

from config.models import default_config_payload
from config.validation import validate_config_payload
from ei.v3_models import (
    AccountDataDeletionStatusV3,
    CatalogRecordV3,
    CatalogShardV3,
    ComposeResponseV3,
    ConsentStateV3,
    EiV3Event,
    EvaluationMetricsV3,
    FeedbackBatchRequestV3,
    FeedbackEventV3,
    HomepageCompositionV3,
    HomepageRailItemV3,
    HomepageRailV3,
    IngestBatchRequestV3,
    IngestBatchResponseV3,
    UserUnderstandingProfileV3,
)
from gateway import (
    GatewayError,
    GatewayErrorKind,
    GatewayRequestOptions,
    GatewayRuntimeConfig,
    ModelGateway,
    TaskPriority,
)
from tests.test_model_gateway import _MockAdapter, _SampleSchema


def test_control_plane_ei_v3_fields_roundtrip_and_hidden_from_public_bootstrap():
    cfg = default_config_payload()
    assert cfg.intelligence.eiV3Enabled is True
    assert cfg.intelligence.embeddingDimensionality == 256
    assert cfg.intelligence.homepageCompositionTtlSec == 1800
    assert cfg.intelligence.catalogIndexingEnabled is True
    assert cfg.intelligence.semanticRetrievalEnabled is True

    raw = cfg.model_dump(mode="json")
    raw["intelligence"]["userUnderstandingRefreshIntervalSec"] = 900
    raw["intelligence"]["taskRoutes"] = {
        "homepage_composition": {
            "primaryModel": "gemini-3.5-flash-lite",
            "fallbackModels": ["gemini-3.8-flash"],
            "timeoutSec": 12.0,
            "maxConcurrency": 6,
            "thinkingLevel": "minimal",
        },
        "semantic_embedding": {
            "primaryModel": "gemini-embedding-001",
            "fallbackModels": [],
            "timeoutSec": 8.0,
            "maxConcurrency": 6,
        },
    }
    validated, errs = validate_config_payload(raw)
    assert not errs and validated is not None
    assert validated.intelligence.userUnderstandingRefreshIntervalSec == 900

    gw_cfg = GatewayRuntimeConfig.model_validate(validated.intelligence.model_dump(mode="json"))
    assert gw_cfg.embeddingDimensionality == 256
    assert gw_cfg.userUnderstandingRefreshIntervalSec == 900


def test_gateway_semantic_embedding_and_homepage_composition_routing():
    adapter = _MockAdapter()
    gw = ModelGateway(adapter=adapter)

    emb_res = asyncio.run(
        gw.embed_text(
            options=GatewayRequestOptions(
                task="semantic_embedding",
                priority=TaskPriority.CATALOGUE_BACKGROUND,
                cacheKey="emb:test:1",
                cacheTtlSec=300.0,
            ),
            text="slow burn psychological mystery set on a space station",
        )
    )
    assert emb_res.model == "gemini-embedding-001"
    assert emb_res.primaryModelAttempted == "gemini-embedding-001"
    assert emb_res.fallbackUsed is False
    assert emb_res.embeddingValues is not None
    assert len(emb_res.embeddingValues) == 256

    emb_cached = asyncio.run(
        gw.embed_text(
            options=GatewayRequestOptions(
                task="semantic_embedding",
                priority=TaskPriority.CATALOGUE_BACKGROUND,
                cacheKey="emb:test:1",
                cacheTtlSec=300.0,
            ),
            text="slow burn psychological mystery set on a space station",
        )
    )
    assert emb_cached.cached is True
    assert len([c for c in adapter.calls if c["op"] == "embed"]) == 1

    comp_res = asyncio.run(
        gw.generate_structured(
            options=GatewayRequestOptions(task="homepage_composition", priority=TaskPriority.USER_FACING),
            contents=[{"role": "user", "parts": [{"text": "compose"}]}],
            response_schema_model=_SampleSchema,
        )
    )
    assert comp_res.model == "gemini-3.5-flash-lite"
    assert comp_res.fallbackUsed is False

    snap = gw.get_metrics_snapshot()
    assert snap["taskCounts"]["semantic_embedding"] == 1
    assert snap["taskCounts"]["homepage_composition"] == 1
    assert "semantic_embedding" in snap["taskCostsUsd"]
    assert snap["eiV3Policy"]["embeddingDimensionality"] == 256


def test_per_model_quota_exhausted_does_not_lock_out_sibling_models_and_records_fallback():
    adapter = _MockAdapter()
    policy = GatewayRuntimeConfig(maxRetriesPerModel=0, circuitFailureThreshold=2)
    gw = ModelGateway(adapter=adapter, policy_loader=lambda: policy)

    async def hydrogen_quota_429(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        if model == "gemini-4-hydrogen":
            raise GatewayError(
                GatewayErrorKind.QUOTA_EXHAUSTED,
                "Quota exceeded for gemini-4-hydrogen",
                status_code=429,
                retryable=True,
                retry_after_sec=30.0,
                model=model,
            )
        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps({"label": "scifi", "score": 0.92})}]}}],
            "usageMetadata": {"promptTokenCount": 80, "candidatesTokenCount": 14},
        }

    adapter.gen_handler = hydrogen_quota_429
    res = asyncio.run(
        gw.generate_structured(
            options=GatewayRequestOptions(task="user_understanding"),
            contents=[{"role": "user", "parts": [{"text": "profile synth"}]}],
            response_schema_model=_SampleSchema,
        )
    )
    assert res.primaryModelAttempted == "gemini-4-hydrogen"
    assert res.model == "gemini-3.5-flash-lite"
    assert res.fallbackUsed is True
    assert res.attemptErrors == ["gemini-4-hydrogen:QUOTA_EXHAUSTED"]

    # Sibling homepage_composition model must still succeed without project-wide lockout
    comp = asyncio.run(
        gw.generate_structured(
            options=GatewayRequestOptions(task="homepage_composition"),
            contents=[{"role": "user", "parts": [{"text": "compose"}]}],
            response_schema_model=_SampleSchema,
        )
    )
    assert comp.model == "gemini-3.5-flash-lite"
    snap = gw.get_metrics_snapshot()
    assert snap["projectQuotaCooldownSec"] == 0.0
    assert snap["models"]["gemini-4-hydrogen"]["circuitOpen"] is True
    assert snap["fallbackCounts"]["user_understanding"] == 1


def test_ei_v3_models_validate_full_contracts():
    ev = EiV3Event(
        eventId="evt-search-1",
        signalType="SEARCH_QUERY",
        surfaceScope="MOVIES",
        sourceSurface="search_bar",
        sessionId="sess-1",
        searchQuery="slow burn korean thriller",
        searchPosition=2,
        searchFilters={"genre": "thriller"},
        createdAtMs=1796160000000,
    )
    req = IngestBatchRequestV3(deviceId="dev-1", sessionId="sess-1", clientConsentState=True, events=[ev])
    assert req.schemaVersion == 3

    resp = IngestBatchResponseV3(
        scopeKey="uid:u1",
        consentActive=True,
        acceptedIds=["evt-search-1"],
        acceptedCount=1,
        profileDirty=True,
        snapshotDirty=True,
        dirtySignalCount=1,
        refreshRecommended=False,
    )
    assert resp.acceptedCount == 1

    rec_item = HomepageRailItemV3(
        mediaKey="moviebox:101",
        title="Decision to Leave",
        kind="movie",
        genres=["Mystery", "Romance"],
        recommendationId="rec-1",
        reason="Matches your recent interest in layered detective mysteries.",
        matchedThemes=["obsession", "investigation"],
    )
    comp = HomepageCompositionV3(
        snapshotId="snap-1",
        scopeKey="uid:u1",
        generatedAtMs=1796160000000,
        expiresAtMs=1796161800000,
        staleUntilMs=1796246400000,
        profileVersion=2,
        personalized=True,
        usedCloudModel=True,
        modelUsed="gemini-3.5-flash-lite",
        rails=[
            HomepageRailV3(
                id="picked_for_you",
                title="Picked For You",
                strategy="personalized_discovery",
                recommendationId="rec-1",
                items=[rec_item],
            )
        ],
    )
    comp_resp = ComposeResponseV3(composition=comp, servedFromCache=True)
    assert comp_resp.composition.rails[0].items[0].mediaKey == "moviebox:101"

    fb = FeedbackBatchRequestV3(
        events=[
            FeedbackEventV3(
                feedbackId="fb-1",
                recommendationId="rec-1",
                snapshotId="snap-1",
                railId="picked_for_you",
                strategy="personalized_discovery",
                mediaKey="moviebox:101",
                action="open",
                positionIndex=0,
                createdAtMs=1796160010000,
            )
        ]
    )
    assert fb.events[0].action == "open"

    default_consent = ConsentStateV3()
    assert default_consent.cloudPersonalizationConsent is True
    assert default_consent.assistantPersonalContextEnabled is True
    consent = ConsentStateV3(scopeKey="uid:u1", cloudPersonalizationConsent=True)
    profile = UserUnderstandingProfileV3(scopeKey="uid:u1", longTermInterests={"thriller": 2.4})
    shard = CatalogShardV3(
        shardId="shard_00",
        records={"moviebox:101": CatalogRecordV3(mediaKey="moviebox:101", title="Decision to Leave")},
    )
    deletion = AccountDataDeletionStatusV3(deletionId="del-1", scopeKey="uid:u1", status="COMPLETED")
    metrics = EvaluationMetricsV3(impressions=10, opens=3, openRate=0.3)
    assert consent.cloudPersonalizationConsent is True
    assert profile.longTermInterests["thriller"] == 2.4
    assert shard.records["moviebox:101"].title == "Decision to Leave"
    assert deletion.idempotent is True
    assert metrics.openRate == 0.3
