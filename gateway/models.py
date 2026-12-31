"""Models, pricing tables, Decision 1 schemas, and policy contracts for Laterbox Model Gateway."""

from __future__ import annotations

from enum import Enum, IntEnum
import math
import re
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TaskPriority(IntEnum):
    USER_FACING = 1
    USER_UNDERSTANDING = 2
    CATALOGUE_BACKGROUND = 3


class GatewayErrorKind(str, Enum):
    NOT_CONFIGURED = "NOT_CONFIGURED"
    GATEWAY_PAUSED = "GATEWAY_PAUSED"
    MODEL_DISABLED = "MODEL_DISABLED"
    QUOTA_EXHAUSTED = "QUOTA_EXHAUSTED"
    CIRCUIT_OPEN = "CIRCUIT_OPEN"
    RATE_LIMITED = "RATE_LIMITED"
    SERVER_ERROR = "SERVER_ERROR"
    TIMEOUT = "TIMEOUT"
    CONNECTION_ERROR = "CONNECTION_ERROR"
    AUTH_FAILED = "AUTH_FAILED"
    INVALID_REQUEST = "INVALID_REQUEST"
    SCHEMA_MISMATCH = "SCHEMA_MISMATCH"
    SAFETY_BLOCKED = "SAFETY_BLOCKED"
    CANCELLED = "CANCELLED"
    UNKNOWN = "UNKNOWN"


class GatewayError(RuntimeError):
    """Structured non-leaking gateway exception used for fallback and metrics."""

    def __init__(
        self,
        kind: GatewayErrorKind,
        message: str,
        *,
        status_code: Optional[int] = None,
        retryable: bool = False,
        retry_after_sec: Optional[float] = None,
        model: Optional[str] = None,
        provider: str = "google_gemini",
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after_sec = retry_after_sec
        self.model = model
        self.provider = provider


TaskKind = Literal[
    "routine_extraction",
    "user_understanding",
    "catalogue_enrichment",
    "recommendation_reasoning",
    "homepage_composition",
    "semantic_embedding",
    "decision_validation",
    "assistant_reasoning",
    "title_generation",
    "assistant_tts",
    "speech_transcribe",
]


_MODEL_ID_RE = re.compile(r"^[a-zA-Z0-9._-]+$")


class TaskRouteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primaryModel: str = Field(min_length=1, max_length=96, pattern=r"^[a-zA-Z0-9._-]+$")
    fallbackModels: List[str] = Field(default_factory=list, max_length=6)
    timeoutSec: float = Field(default=25.0, ge=2.0, le=55.0)
    maxConcurrency: int = Field(default=6, ge=1, le=64)
    thinkingLevel: Optional[str] = Field(default=None, max_length=16)

    @field_validator("fallbackModels")
    @classmethod
    def _validate_fallback_models(cls, values: List[str]) -> List[str]:
        for item in values:
            if not _MODEL_ID_RE.fullmatch(item or ""):
                raise ValueError(f"Invalid model identifier: {item!r}")
        return values


class GatewayRuntimeConfig(BaseModel):
    """Runtime-configurable policy managed via backend defaults + Control Centre."""

    model_config = ConfigDict(extra="ignore")

    globalPaused: bool = False
    pausedReason: str = Field(default="", max_length=240)
    disabledModels: List[str] = Field(default_factory=list, max_length=32)
    dailyTokenBudget: int = Field(default=2_000_000, ge=0, le=500_000_000)
    monthlyCostBudgetUsd: float = Field(default=50.0, ge=0.0, le=50_000.0)
    maxRetriesPerModel: int = Field(default=1, ge=0, le=4)
    circuitFailureThreshold: int = Field(default=4, ge=2, le=20)
    circuitCooldownSec: float = Field(default=45.0, ge=5.0, le=600.0)
    projectQuotaCooldownSec: float = Field(default=20.0, ge=5.0, le=300.0)
    taskRoutes: Dict[str, TaskRouteConfig] = Field(default_factory=dict)
    decision1FitConfidenceMin: float = Field(default=0.55, ge=0.0, le=0.99)
    decision1ClassificationConfidenceMin: float = Field(default=0.60, ge=0.0, le=0.99)

    # EI 3.0 operational & refresh policy controls
    eiV3Enabled: bool = True
    userUnderstandingRefreshIntervalSec: int = Field(default=1800, ge=60, le=604800)
    userUnderstandingMinSignalsForRefresh: int = Field(default=3, ge=1, le=100)
    homepageCompositionTtlSec: int = Field(default=1800, ge=60, le=604800)
    homepageCompositionStaleMaxSec: int = Field(default=86400, ge=300, le=2592000)
    catalogIndexingEnabled: bool = True
    semanticRetrievalEnabled: bool = True
    embeddingDimensionality: int = Field(default=256, ge=64, le=1536)
    maxComposeRefreshesPerUserPerHour: int = Field(default=12, ge=1, le=240)
    refreshLeaseTtlSec: int = Field(default=45, ge=5, le=300)
    refreshMaxConcurrency: int = Field(default=4, ge=1, le=32)

    # EI 3.0 Unified Catalog Understanding, Ingestion & Availability Controls
    catalogSweepPagesPerInvocation: int = Field(default=15, ge=1, le=60)
    catalogRefreshIntervalSec: int = Field(default=3600, ge=300, le=604800)
    metadataFreshnessTtlSec: int = Field(default=86400, ge=600, le=2592000)
    hydrationMaxItemsPerInvocation: int = Field(default=15, ge=0, le=60)
    hydrationCooldownSec: int = Field(default=900, ge=60, le=86400)
    geminiCatalogEnrichmentEnabled: bool = True
    catalogEnrichmentMaxPerInvocation: int = Field(default=3, ge=0, le=20)
    catalogEnrichmentMinPopularity: float = Field(default=5.5, ge=0.0, le=10.0)
    catalogEnrichmentRefreshSec: int = Field(default=604800, ge=3600, le=5184000)
    catalogWebSearchGroundingEnabled: bool = False
    embeddingMaxPerInvocation: int = Field(default=30, ge=0, le=100)
    streamVerificationEnabled: bool = True
    streamVerificationTtlSec: int = Field(default=21600, ge=300, le=604800)
    streamVerificationMaxChecksPerCompose: int = Field(default=2, ge=0, le=8)
    streamVerificationCronBudget: int = Field(default=8, ge=0, le=30)
    allowUnknownStreamStatusInRecommendations: bool = True
    includeTonightsThreeInCompose: bool = False
    catalogProviders: Dict[str, Dict[str, Any]] = Field(
        default_factory=lambda: {
            "moviebox": {
                "providerId": "moviebox",
                "enabled": True,
                "priority": 100,
                "requestsPerMinute": 45,
                "maxConcurrency": 3,
            }
        }
    )


# Verified live Nov/Dec 2026 model pricing (USD per 1M tokens: input, output, cached_input)
# Unknown or unlisted model IDs fall back in estimate_cost_usd() to conservative Flash rates.
MODEL_PRICING_PER_1M_USD: Dict[str, Tuple[float, float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50, 0.03),
    "gemini-3.6-flash": (0.75, 3.75, 0.075),
    "gemini-3.8-flash": (0.75, 3.75, 0.075),
    "gemini-4-hydrogen": (1.50, 7.50, 0.075),
    "gemini-4-carbon": (2.00, 10.00, 0.10),
    "gemini-4-neon": (3.00, 15.00, 0.15),
    "gemini-decision-1": (0.10, 0.00, 0.10),
    "gemini-embedding-001": (0.15, 0.00, 0.015),
    "gemini-3.8-flash-lite-tts": (0.50, 12.00, 0.05),
    "gemini-3.8-flash-tts": (0.75, 12.00, 0.075),
    "gemini-3.1-flash-tts-preview": (0.50, 12.00, 0.05),
    "gemini-3.5-transcribe": (2.00, 12.00, 0.20),
    "gemini-flash-lite-latest": (0.30, 2.50, 0.03),
    "gemini-3-flash-preview": (0.75, 3.75, 0.075),
}


DEFAULT_TASK_ROUTES: Dict[str, TaskRouteConfig] = {
    "routine_extraction": TaskRouteConfig(
        primaryModel="gemini-3.5-flash-lite",
        fallbackModels=[
            "gemini-3.8-flash",
            "gemini-flash-lite-latest",
            "gemini-3-flash-preview",
            "gemini-3.6-flash",
        ],
        timeoutSec=8.0,
        maxConcurrency=8,
        thinkingLevel="minimal",
    ),
    "user_understanding": TaskRouteConfig(
        primaryModel="gemini-4-hydrogen",
        fallbackModels=[
            "gemini-3.5-flash-lite",
            "gemini-3.8-flash",
            "gemini-3-flash-preview",
            "gemini-3.6-flash",
        ],
        timeoutSec=14.0,
        maxConcurrency=4,
        thinkingLevel="low",
    ),
    "catalogue_enrichment": TaskRouteConfig(
        primaryModel="gemini-4-hydrogen",
        fallbackModels=[
            "gemini-3.5-flash-lite",
            "gemini-3.8-flash",
            "gemini-3-flash-preview",
            "gemini-3.6-flash",
        ],
        timeoutSec=14.0,
        maxConcurrency=3,
        thinkingLevel="low",
    ),
    "recommendation_reasoning": TaskRouteConfig(
        primaryModel="gemini-3.5-flash-lite",
        fallbackModels=[
            "gemini-3.8-flash",
            "gemini-4-hydrogen",
            "gemini-3-flash-preview",
            "gemini-3.6-flash",
        ],
        timeoutSec=9.0,
        maxConcurrency=4,
        thinkingLevel="minimal",
    ),
    "homepage_composition": TaskRouteConfig(
        primaryModel="gemini-3.5-flash-lite",
        fallbackModels=[
            "gemini-3.8-flash",
            "gemini-3-flash-preview",
            "gemini-3.6-flash",
        ],
        timeoutSec=12.0,
        maxConcurrency=6,
        thinkingLevel="minimal",
    ),
    "semantic_embedding": TaskRouteConfig(
        primaryModel="gemini-embedding-001",
        fallbackModels=[],
        timeoutSec=8.0,
        maxConcurrency=6,
        thinkingLevel=None,
    ),
    "decision_validation": TaskRouteConfig(
        primaryModel="gemini-decision-1",
        fallbackModels=[],
        timeoutSec=6.0,
        maxConcurrency=6,
        thinkingLevel=None,
    ),
    "assistant_reasoning": TaskRouteConfig(
        primaryModel="gemini-4-hydrogen",
        fallbackModels=[
            "gemini-3.8-flash",
            "gemini-3.5-flash-lite",
            "gemini-3-flash-preview",
            "gemini-flash-lite-latest",
            "gemini-3.6-flash",
        ],
        timeoutSec=22.0,
        maxConcurrency=6,
        thinkingLevel="low",
    ),
    "title_generation": TaskRouteConfig(
        primaryModel="gemini-3.5-flash-lite",
        fallbackModels=[
            "gemini-flash-lite-latest",
            "gemini-3.8-flash",
            "gemini-3-flash-preview",
            "gemini-3.6-flash",
        ],
        timeoutSec=8.0,
        maxConcurrency=6,
        thinkingLevel="minimal",
    ),
    "assistant_tts": TaskRouteConfig(
        primaryModel="gemini-3.8-flash-lite-tts",
        fallbackModels=["gemini-3.1-flash-tts-preview", "gemini-3.8-flash-tts"],
        timeoutSec=22.0,
        maxConcurrency=4,
        thinkingLevel=None,
    ),
    "speech_transcribe": TaskRouteConfig(
        primaryModel="gemini-3.5-transcribe",
        fallbackModels=[
            "gemini-3.5-flash-lite",
            "gemini-3.8-flash",
            "gemini-3-flash-preview",
            "gemini-3.6-flash",
        ],
        timeoutSec=25.0,
        maxConcurrency=4,
        thinkingLevel=None,
    ),
}


def estimate_cost_usd(
    model: str,
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cached_tokens: int = 0,
) -> float:
    rates = MODEL_PRICING_PER_1M_USD.get(model, (0.75, 3.75, 0.075))
    fresh_in = max(0, input_tokens - max(0, cached_tokens))
    total = (
        (fresh_in / 1_000_000.0) * rates[0]
        + (max(0, cached_tokens) / 1_000_000.0) * rates[2]
        + (max(0, output_tokens) / 1_000_000.0) * rates[1]
    )
    return round(total, 6)


class GatewayRequestOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: TaskKind
    priority: TaskPriority = TaskPriority.USER_FACING
    cacheKey: Optional[str] = None
    cacheTtlSec: float = Field(default=0.0, ge=0.0, le=86400.0)
    idempotencyKey: Optional[str] = None
    budgetReservationTokens: int = Field(default=0, ge=0, le=500_000)
    useGoogleSearchGrounding: bool = False
    enforceWallClockDeadline: bool = False


class GatewayResult(BaseModel):
    model_config = ConfigDict(extra="allow")

    provider: str = "google_gemini"
    model: str
    task: str
    primaryModelAttempted: Optional[str] = None
    fallbackUsed: bool = False
    attemptErrors: List[str] = Field(default_factory=list)
    cached: bool = False
    latencyMs: int = 0
    inputTokens: int = 0
    outputTokens: int = 0
    cachedTokens: int = 0
    estimatedCostUsd: float = 0.0
    text: Optional[str] = None
    parsedJson: Optional[Any] = None
    embeddingValues: Optional[List[float]] = None
    rawPayload: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Gemini Decision 1 (`POST /v1beta/decisions`) schemas & strict validator
# ---------------------------------------------------------------------------


class DecisionQuestionNoul(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["noul"] = "noul"
    instructions: str = Field(min_length=1, max_length=4000)
    criteria: Optional[Dict[str, str]] = None


class DecisionQuestionChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["choice"] = "choice"
    instructions: str = Field(min_length=1, max_length=4000)
    criteria: Dict[str, str] = Field(min_length=2, max_length=255)


class DecisionQuestionScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["score"] = "score"
    instructions: str = Field(min_length=1, max_length=4000)
    criteria: List[str] = Field(min_length=2, max_length=255)


DecisionQuestion = Union[
    DecisionQuestionNoul,
    DecisionQuestionChoice,
    DecisionQuestionScore,
]


class DecisionAnswer(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["noul", "choice", "score"]
    confidence: float = Field(ge=0.0, le=1.0)
    noul: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    choice: Optional[str] = None
    score: Optional[float] = None
    probabilities: Optional[Dict[str, float]] = None
    legend: Optional[Dict[str, str]] = None


class DecisionResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    answers: Dict[str, DecisionAnswer]
    usage: Dict[str, Any] = Field(default_factory=dict)
    model: str = "gemini-decision-1"
    latencyMs: int = 0
    cached: bool = False


def _validate_probability_map(
    key: str,
    probs: Optional[Dict[str, Any]],
    expected_keys: List[str],
    tol: float = 0.025,
) -> Dict[str, float]:
    if not isinstance(probs, dict):
        raise GatewayError(
            GatewayErrorKind.SCHEMA_MISMATCH,
            f"Decision answer '{key}' missing probabilities map.",
            model="gemini-decision-1",
        )
    if set(probs.keys()) != set(expected_keys):
        raise GatewayError(
            GatewayErrorKind.SCHEMA_MISMATCH,
            f"Decision answer '{key}' probabilities keys mismatch.",
            model="gemini-decision-1",
        )
    clean: Dict[str, float] = {}
    total = 0.0
    for opt_k, raw_v in probs.items():
        if not isinstance(raw_v, (int, float)) or isinstance(raw_v, bool) or not math.isfinite(float(raw_v)):
            raise GatewayError(
                GatewayErrorKind.SCHEMA_MISMATCH,
                f"Decision answer '{key}' has non-numeric probability.",
                model="gemini-decision-1",
            )
        val = float(raw_v)
        if val < -1e-6 or val > 1.0 + 1e-6:
            raise GatewayError(
                GatewayErrorKind.SCHEMA_MISMATCH,
                f"Decision answer '{key}' probability out of [0,1].",
                model="gemini-decision-1",
            )
        clean[str(opt_k)] = max(0.0, min(1.0, val))
        total += clean[str(opt_k)]
    if abs(total - 1.0) > tol:
        raise GatewayError(
            GatewayErrorKind.SCHEMA_MISMATCH,
            f"Decision answer '{key}' probabilities sum to {total:.3f}.",
            model="gemini-decision-1",
        )
    return clean


def validate_decisions_response(
    raw_response: Dict[str, Any],
    questions: Dict[str, DecisionQuestion],
    *,
    model: str = "gemini-decision-1",
    tol: float = 0.025,
) -> DecisionResponse:
    """Strictly validates a Gemini Decisions API JSON payload against typed questions."""
    if not isinstance(raw_response, dict):
        raise GatewayError(
            GatewayErrorKind.SCHEMA_MISMATCH,
            "Decisions API returned non-object payload.",
            model=model,
        )
    if "error" in raw_response and isinstance(raw_response["error"], dict):
        err = raw_response["error"]
        err_code = str(err.get("code") or "").lower()
        if err_code in {"safety", "prohibited_content", "blocklist", "image_safety", "content_blocked"}:
            raise GatewayError(
                GatewayErrorKind.SAFETY_BLOCKED,
                f"Decisions API safety blocked request ({err_code}).",
                status_code=400,
                model=model,
            )
        raise GatewayError(
            GatewayErrorKind.INVALID_REQUEST,
            str(err.get("message") or "Decisions API returned error payload."),
            status_code=400,
            model=model,
        )

    raw_answers = raw_response.get("answers")
    if not isinstance(raw_answers, dict) or set(raw_answers.keys()) != set(questions.keys()):
        raise GatewayError(
            GatewayErrorKind.SCHEMA_MISMATCH,
            "Decisions API answers keys do not match request questions.",
            model=model,
        )

    usage = raw_response.get("usage") if isinstance(raw_response.get("usage"), dict) else {}
    out_tokens = usage.get("total_output_tokens", 0)
    if out_tokens not in (0, None):
        raise GatewayError(
            GatewayErrorKind.SCHEMA_MISMATCH,
            f"Decisions API returned unexpected output tokens ({out_tokens}).",
            model=model,
        )

    validated_answers: Dict[str, DecisionAnswer] = {}
    for qkey, question in questions.items():
        ans = raw_answers.get(qkey)
        if not isinstance(ans, dict):
            raise GatewayError(
                GatewayErrorKind.SCHEMA_MISMATCH,
                f"Decision answer '{qkey}' is not an object.",
                model=model,
            )
        atype = ans.get("type")
        if atype != question.type:
            raise GatewayError(
                GatewayErrorKind.SCHEMA_MISMATCH,
                f"Decision answer '{qkey}' type {atype!r} != {question.type!r}.",
                model=model,
            )
        conf = ans.get("confidence")
        if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not (0.0 <= float(conf) <= 1.0):
            raise GatewayError(
                GatewayErrorKind.SCHEMA_MISMATCH,
                f"Decision answer '{qkey}' has invalid confidence.",
                model=model,
            )
        conf_f = float(conf)

        if question.type == "noul":
            p = ans.get("noul")
            if not isinstance(p, (int, float)) or isinstance(p, bool) or not (0.01 - 1e-6 <= float(p) <= 0.99 + 1e-6):
                raise GatewayError(
                    GatewayErrorKind.SCHEMA_MISMATCH,
                    f"Decision answer '{qkey}' noul value out of [0.01, 0.99].",
                    model=model,
                )
            p_f = float(p)
            if abs(conf_f - max(p_f, 1.0 - p_f)) > tol:
                raise GatewayError(
                    GatewayErrorKind.SCHEMA_MISMATCH,
                    f"Decision answer '{qkey}' confidence inconsistent with noul.",
                    model=model,
                )
            validated_answers[qkey] = DecisionAnswer(type="noul", noul=p_f, confidence=conf_f)

        elif question.type == "choice":
            probs = _validate_probability_map(qkey, ans.get("probabilities"), list(question.criteria.keys()), tol=tol)
            chosen = ans.get("choice")
            if not isinstance(chosen, str) or chosen not in question.criteria:
                raise GatewayError(
                    GatewayErrorKind.SCHEMA_MISMATCH,
                    f"Decision answer '{qkey}' returned unknown choice.",
                    model=model,
                )
            if probs[chosen] + tol < max(probs.values()):
                raise GatewayError(
                    GatewayErrorKind.SCHEMA_MISMATCH,
                    f"Decision answer '{qkey}' choice does not match top probability.",
                    model=model,
                )
            if abs(conf_f - probs[chosen]) > tol:
                raise GatewayError(
                    GatewayErrorKind.SCHEMA_MISMATCH,
                    f"Decision answer '{qkey}' confidence inconsistent with choice probability.",
                    model=model,
                )
            validated_answers[qkey] = DecisionAnswer(
                type="choice",
                choice=chosen,
                probabilities=probs,
                confidence=conf_f,
            )

        else:  # score
            levels = [str(i) for i in range(len(question.criteria))]
            probs = _validate_probability_map(qkey, ans.get("probabilities"), levels, tol=tol)
            raw_score = ans.get("score")
            if not isinstance(raw_score, (int, float)) or isinstance(raw_score, bool):
                raise GatewayError(
                    GatewayErrorKind.SCHEMA_MISMATCH,
                    f"Decision answer '{qkey}' missing numeric score.",
                    model=model,
                )
            score_f = float(raw_score)
            expected_mean = sum(int(k) * v for k, v in probs.items())
            if abs(score_f - expected_mean) > 0.08:
                raise GatewayError(
                    GatewayErrorKind.SCHEMA_MISMATCH,
                    f"Decision answer '{qkey}' score {score_f:.3f} != expected mean {expected_mean:.3f}.",
                    model=model,
                )
            if abs(conf_f - max(probs.values())) > tol:
                raise GatewayError(
                    GatewayErrorKind.SCHEMA_MISMATCH,
                    f"Decision answer '{qkey}' confidence inconsistent with top level probability.",
                    model=model,
                )
            legend = ans.get("legend") if isinstance(ans.get("legend"), dict) else None
            validated_answers[qkey] = DecisionAnswer(
                type="score",
                score=score_f,
                probabilities=probs,
                legend=legend,
                confidence=conf_f,
            )

    return DecisionResponse(answers=validated_answers, usage=usage, model=model)
