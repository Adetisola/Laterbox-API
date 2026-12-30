"""Tests for Laterbox central Model Gateway, fallback chains, circuit breakers, quotas, and Decision 1 validation."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

import pytest
from pydantic import BaseModel

from gateway import (
    DecisionQuestionChoice,
    DecisionQuestionNoul,
    DecisionQuestionScore,
    GatewayError,
    GatewayErrorKind,
    GatewayRequestOptions,
    GatewayRuntimeConfig,
    ModelGateway,
    TaskPriority,
    TaskRouteConfig,
)
from gateway.models import validate_decisions_response


class _SampleSchema(BaseModel):
    label: str
    score: float


class _MockAdapter:
    def __init__(self, *, configured: bool = True) -> None:
        self.configured = configured
        self.calls: List[Dict[str, Any]] = []
        self.gen_handler = None
        self.decide_handler = None
        self.embed_handler = None

    def is_configured(self) -> bool:
        return self.configured

    async def generate_content(self, *, model: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
        self.calls.append({"op": "generate", "model": model, "payload": payload, "timeout": timeout_sec})
        if self.gen_handler is not None:
            return await self.gen_handler(model, payload)
        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps({"label": "thriller", "score": 0.9})}]}}],
            "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 15, "cachedContentTokenCount": 20},
        }

    async def embed_content(self, *, model: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
        self.calls.append({"op": "embed", "model": model, "payload": payload, "timeout": timeout_sec})
        if self.embed_handler is not None:
            return await self.embed_handler(model, payload)
        dim = int(payload.get("outputDimensionality") or 256)
        return {"embedding": {"values": [0.125] * dim}}

    async def decide(self, *, model: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
        self.calls.append({"op": "decide", "model": model, "payload": payload, "timeout": timeout_sec})
        if self.decide_handler is not None:
            return await self.decide_handler(model, payload)
        return {
            "answers": {
                "is_good": {"type": "noul", "noul": 0.88, "confidence": 0.88},
                "bucket": {
                    "type": "choice",
                    "choice": "scifi",
                    "probabilities": {"scifi": 0.78, "drama": 0.14, "other": 0.08},
                    "confidence": 0.78,
                },
                "fit": {
                    "type": "score",
                    "score": 2.4,
                    "probabilities": {"0": 0.05, "1": 0.10, "2": 0.35, "3": 0.40, "4": 0.10},
                    "confidence": 0.40,
                },
            },
            "usage": {"total_input_tokens": 250, "total_output_tokens": 0},
        }


def test_gateway_routes_primary_caches_and_tracks_usage():
    adapter = _MockAdapter()
    gw = ModelGateway(adapter=adapter)
    opts = GatewayRequestOptions(
        task="routine_extraction",
        priority=TaskPriority.USER_FACING,
        cacheKey="k1",
        cacheTtlSec=60.0,
    )

    r1 = asyncio.run(
        gw.generate_structured(
            options=opts,
            contents=[{"role": "user", "parts": [{"text": "hello"}]}],
            response_schema_model=_SampleSchema,
        )
    )
    assert r1.model == "gemini-3.5-flash-lite"
    assert r1.cached is False
    assert r1.parsedJson == {"label": "thriller", "score": 0.9}
    assert r1.inputTokens == 120
    assert r1.outputTokens == 15
    assert r1.estimatedCostUsd > 0

    # Cache hit skips upstream adapter call
    r2 = asyncio.run(
        gw.generate_structured(
            options=opts,
            contents=[{"role": "user", "parts": [{"text": "hello"}]}],
            response_schema_model=_SampleSchema,
        )
    )
    assert r2.cached is True
    assert len(adapter.calls) == 1

    snap = gw.get_metrics_snapshot()
    assert snap["dailyRequests"] == 1
    assert snap["cacheHits"] == 1
    assert snap["cacheMisses"] == 1


def test_gateway_fallback_on_5xx_and_no_retry_on_400_or_401():
    adapter = _MockAdapter()
    policy = GatewayRuntimeConfig(maxRetriesPerModel=0, circuitFailureThreshold=2)
    gw = ModelGateway(adapter=adapter, policy_loader=lambda: policy)

    async def fail_primary_503(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        if model == "gemini-4-hydrogen":
            raise GatewayError(GatewayErrorKind.SERVER_ERROR, "503 unavailable", status_code=503, retryable=True, model=model)
        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps({"label": "drama", "score": 0.8})}]}}],
            "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 10},
        }

    adapter.gen_handler = fail_primary_503
    res = asyncio.run(
        gw.generate_structured(
            options=GatewayRequestOptions(task="user_understanding"),
            contents=[{"role": "user", "parts": [{"text": "synth"}]}],
            response_schema_model=_SampleSchema,
        )
    )
    assert res.model == "gemini-3.5-flash-lite"
    assert [c["model"] for c in adapter.calls] == ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]

    # 401 AUTH_FAILED fails immediately without fallback churn
    adapter.calls.clear()

    async def fail_401(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise GatewayError(GatewayErrorKind.AUTH_FAILED, "bad key", status_code=401, retryable=False, model=model)

    adapter.gen_handler = fail_401
    with pytest.raises(GatewayError) as exc_info:
        asyncio.run(
            gw.generate_structured(
                options=GatewayRequestOptions(task="user_understanding"),
                contents=[{"role": "user", "parts": [{"text": "synth"}]}],
            )
        )
    assert exc_info.value.kind == GatewayErrorKind.AUTH_FAILED
    assert len(adapter.calls) == 1

    # 400 INVALID_REQUEST fails immediately on first model without fallback
    adapter.calls.clear()
    policy2 = GatewayRuntimeConfig(maxRetriesPerModel=2)
    gw2 = ModelGateway(adapter=adapter, policy_loader=lambda: policy2)

    async def fail_400(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise GatewayError(GatewayErrorKind.INVALID_REQUEST, "bad input", status_code=400, retryable=False, model=model)

    adapter.gen_handler = fail_400
    with pytest.raises(GatewayError) as exc_bad:
        asyncio.run(
            gw2.generate_structured(
                options=GatewayRequestOptions(task="routine_extraction"),
                contents=[{"role": "user", "parts": [{"text": "bad"}]}],
            )
        )
    assert exc_bad.value.kind == GatewayErrorKind.INVALID_REQUEST
    assert len(adapter.calls) == 1


def test_gateway_circuit_breaker_pause_disabled_models_and_budget():
    adapter = _MockAdapter()
    cfg = GatewayRuntimeConfig(
        maxRetriesPerModel=0,
        circuitFailureThreshold=2,
        circuitCooldownSec=60.0,
        dailyTokenBudget=500,
    )
    gw = ModelGateway(adapter=adapter, policy_loader=lambda: cfg)

    async def always_fail(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise GatewayError(GatewayErrorKind.RATE_LIMITED, "429", status_code=429, retryable=True, model=model)

    adapter.gen_handler = always_fail
    for _ in range(2):
        with pytest.raises(GatewayError):
            asyncio.run(
                gw.generate_structured(
                    options=GatewayRequestOptions(task="decision_validation"),  # only gemini-decision-1
                    contents=[],
                )
            )

    #Wait: test circuit breaker via decision API directly
    adapter.decide_handler = always_fail
    qs = {"q1": DecisionQuestionNoul(instructions="Valid?")}
    for _ in range(2):
        with pytest.raises(GatewayError):
            asyncio.run(gw.decide(options=GatewayRequestOptions(task="decision_validation"), shared_input="x", questions=qs))

    with pytest.raises(GatewayError) as circ_exc:
        asyncio.run(gw.decide(options=GatewayRequestOptions(task="decision_validation"), shared_input="x", questions=qs))
    assert circ_exc.value.kind == GatewayErrorKind.CIRCUIT_OPEN

    # Pause & disabled models enforcement
    cfg.globalPaused = True
    cfg.pausedReason = "Maintenance"
    with pytest.raises(GatewayError) as pause_exc:
        asyncio.run(gw.decide(options=GatewayRequestOptions(task="decision_validation"), shared_input="x", questions=qs))
    assert pause_exc.value.kind == GatewayErrorKind.GATEWAY_PAUSED

    # Budget protection blocks background tasks once daily tokens near cap
    cfg.globalPaused = False
    gw2 = ModelGateway(adapter=_MockAdapter(), policy_loader=lambda: cfg)
    gw2.record_external_call(task="catalogue_enrichment", model="gemini-4-hydrogen", latency_ms=10, input_tokens=460, output_tokens=0)
    with pytest.raises(GatewayError) as budget_exc:
        asyncio.run(
            gw2.generate_structured(
                options=GatewayRequestOptions(task="catalogue_enrichment", priority=TaskPriority.CATALOGUE_BACKGROUND),
                contents=[{"role": "user", "parts": [{"text": "item"}]}],
            )
        )
    assert budget_exc.value.kind == GatewayErrorKind.QUOTA_EXHAUSTED


def test_decision1_validation_accepts_valid_and_rejects_corrupt_responses():
    adapter = _MockAdapter()
    gw = ModelGateway(adapter=adapter)
    questions = {
        "is_good": DecisionQuestionNoul(instructions="Is it good?"),
        "bucket": DecisionQuestionChoice(
            instructions="Which genre fits?",
            criteria={"scifi": "Science fiction", "drama": "Drama", "other": "Other"},
        ),
        "fit": DecisionQuestionScore(
            instructions="Fit score?",
            criteria=["Poor", "Weak", "Moderate", "Strong", "Exceptional"],
        ),
    }

    res = asyncio.run(
        gw.decide(
            options=GatewayRequestOptions(task="decision_validation"),
            shared_input="Sample movie",
            questions=questions,
        )
    )
    assert res.answers["is_good"].noul == pytest.approx(0.88)
    assert res.answers["bucket"].choice == "scifi"
    assert res.answers["fit"].score == pytest.approx(2.4)
    assert res.usage["total_output_tokens"] == 0

    # Reject non-zero output tokens or mismatched probabilities sum
    bad_payload = {
        "answers": {
            "is_good": {"type": "noul", "noul": 0.9, "confidence": 0.9},
            "bucket": {"type": "choice", "choice": "scifi", "probabilities": {"scifi": 0.5, "drama": 0.1, "other": 0.1}, "confidence": 0.5},
            "fit": {"type": "score", "score": 2.4, "probabilities": {"0": 0.05, "1": 0.10, "2": 0.35, "3": 0.40, "4": 0.10}, "confidence": 0.40},
        },
        "usage": {"total_output_tokens": 0},
    }
    with pytest.raises(GatewayError) as bad_exc:
        validate_decisions_response(bad_payload, questions)
    assert bad_exc.value.kind == GatewayErrorKind.SCHEMA_MISMATCH


def test_default_generative_task_routes_include_secondary_flash_fallbacks():
    from gateway.models import DEFAULT_TASK_ROUTES

    generative_tasks = (
        "routine_extraction",
        "user_understanding",
        "catalogue_enrichment",
        "recommendation_reasoning",
        "homepage_composition",
        "assistant_reasoning",
        "title_generation",
        "speech_transcribe",
    )
    for task in generative_tasks:
        route = DEFAULT_TASK_ROUTES[task]
        assert len(route.fallbackModels) <= 6, f"{task} exceeds TaskRouteSpec max_length=6"
        chain = [route.primaryModel, *route.fallbackModels]
        assert "gemini-3-flash-preview" in chain, f"{task} missing gemini-3-flash-preview fallback"
        assert "gemini-3.6-flash" in chain, f"{task} missing gemini-3.6-flash fallback"

def test_classify_http_429_distinguishes_gemini_quota_exhausted_from_transient_rpm():
    from gateway.adapters import classify_http_error

    quota_err = classify_http_error(
        429,
        '{"error":{"code":429,"message":"You exceeded your current quota, please check your plan and billing details.","status":"RESOURCE_EXHAUSTED"}}',
        model="gemini-3.5-flash-lite",
    )
    assert quota_err.kind == GatewayErrorKind.QUOTA_EXHAUSTED
    assert quota_err.retryable is False

    free_tier_err = classify_http_error(
        429,
        '{"error":{"message":"Quota exceeded for free_tier requests."}}',
        model="gemini-3.8-flash",
    )
    assert free_tier_err.kind == GatewayErrorKind.QUOTA_EXHAUSTED
    assert free_tier_err.retryable is False

    rpm_err = classify_http_error(
        429,
        '{"error":{"message":"Quota exceeded for quota metric Requests per minute."}}',
        model="gemini-3.8-flash",
    )
    assert rpm_err.kind == GatewayErrorKind.RATE_LIMITED
    assert rpm_err.retryable is True


def test_gateway_metrics_tracks_task_error_counts_and_rolls_on_new_day():
    adapter = _MockAdapter()
    cfg = GatewayRuntimeConfig(maxRetriesPerModel=0)
    gw = ModelGateway(adapter=adapter, policy_loader=lambda: cfg)

    async def fail_429(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise GatewayError(
            GatewayErrorKind.RATE_LIMITED,
            "429",
            status_code=429,
            retryable=True,
            model=model,
        )

    adapter.gen_handler = fail_429
    with pytest.raises(GatewayError):
        asyncio.run(
            gw.generate_structured(
                options=GatewayRequestOptions(task="homepage_composition"),
                contents=[{"role": "user", "parts": [{"text": "compose"}]}],
            )
        )
    snap = gw.get_metrics_snapshot()
    assert snap["taskCounts"].get("homepage_composition", 0) == 0
    assert snap["taskErrorCounts"]["homepage_composition"] >= 1

    # Simulate UTC day rollover
    gw._day_key = "1999-01-01"
    snap_next_day = gw.get_metrics_snapshot()
    assert snap_next_day["taskErrorCounts"] == {}


def test_multi_quota_falls_through_to_healthy_model_and_keeps_dictation_available():
    adapter = _MockAdapter()
    policy = GatewayRuntimeConfig(taskRoutes={
        "assistant_reasoning": TaskRouteConfig(
            primaryModel="gemini-3.8-flash",
            fallbackModels=["gemini-3.6-flash", "gemini-4-hydrogen", "gemini-3.5-flash-lite"],
        )
    })
    gw = ModelGateway(adapter=adapter, policy_loader=lambda: policy)

    async def generate(model, payload):
        if model in {"gemini-3.8-flash", "gemini-3.6-flash", "gemini-4-hydrogen"}:
            raise GatewayError(GatewayErrorKind.QUOTA_EXHAUSTED, "daily", model=model)
        return {"candidates": [{"content": {"parts": [{"text": "OK"}]}}]}

    adapter.gen_handler = generate
    for task, expected in (("assistant_reasoning", "gemini-3.5-flash-lite"),
                           ("speech_transcribe", "gemini-3.5-transcribe")):
        result = asyncio.run(gw.generate_structured(
            options=GatewayRequestOptions(task=task), contents=[{"parts": [{"text": "hi"}]}]))
        assert result.model == expected
    assert len(adapter.calls) == 5
    assert gw.get_metrics_snapshot()["projectQuotaCooldownSec"] == 0


def test_usage_persists_without_raw_ids_and_reserves_background_capacity(tmp_path, caplog):
    from gateway.usage import UsageLedger, request_state
    path = str(tmp_path / "usage.db")
    ledger = UsageLedger(path)
    model = "gemini-4-hydrogen"
    for user in ("alice", "bob"):
        token = request_state.set({"account_uid": user})
        try:
            assert ledger.admit(model, "catalogue_enrichment", background=True)
        finally:
            request_state.reset(token)
    assert ledger.admit(model, "catalogue_enrichment", background=True)
    assert not ledger.admit(model, "catalogue_enrichment", background=True)
    for _ in range(17):
        assert ledger.admit(model, "assistant_reasoning", background=False)
    ledger.db.close()
    ledger = UsageLedger(path)
    rows = ledger.breakdown(100, 0)
    assert sum(r["attempts"] for r in rows) == 20
    assert len({r["actor"] for r in rows}) == 3
    assert "alice" not in str(rows) and "bob" not in str(rows)
    assert ledger.summary()[model]["thresholdsReached"] == [70, 85, 95]
    assert caplog.text.count("model_quota_alert") == 3
    assert ledger.breakdown(1, 1) == rows[1:2]


def test_daily_reserve_survives_minute_rollover(monkeypatch):
    from gateway.usage import UsageLedger
    for staging, allowed in ((True, 2), (False, 14)):
        ledger = UsageLedger(staging=staging)
        for i in range(allowed + 1):
            monkeypatch.setattr("gateway.usage.time.time", lambda: 1798632000 + i * 61)
            assert ledger.admit("gemini-3.8-flash", "user_understanding", background=True) == (i < allowed)
        assert ledger.admit("gemini-3.8-flash", "assistant_reasoning", background=False)


def test_reserve_does_not_trip_interactive_breakers_or_call_provider():
    adapter = _MockAdapter()
    model = "gemini-4-hydrogen"
    policy = GatewayRuntimeConfig(taskRoutes={"catalogue_enrichment": TaskRouteConfig(primaryModel=model)})
    gw = ModelGateway(adapter=adapter, policy_loader=lambda: policy)
    for _ in range(3):
        assert gw.admit_attempt(model, "catalogue_enrichment", background=True)
    with pytest.raises(GatewayError) as err:
        asyncio.run(gw.generate_structured(
            options=GatewayRequestOptions(task="catalogue_enrichment", priority=TaskPriority.CATALOGUE_BACKGROUND),
            contents=[{"parts": [{"text": "background"}]}]))
    assert err.value.kind == GatewayErrorKind.RATE_LIMITED
    assert not adapter.calls
    assert not gw._is_circuit_open(model)
    result = asyncio.run(gw.generate_structured(
        options=GatewayRequestOptions(task="assistant_reasoning"), contents=[{"parts": [{"text": "hello"}]}]))
    assert result.model == model
    assert len(adapter.calls) == 1
