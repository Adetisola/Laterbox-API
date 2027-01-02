"""Central Laterbox Model Gateway with routing, fallbacks, circuit breakers, quotas, caching, and usage accounting."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import hashlib
import json
import logging
import random
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

from pydantic import BaseModel

from gateway.usage import UsageLedger
from gateway.adapters import GeminiRestAdapter, ProviderAdapter
from gateway.models import (
    DEFAULT_TASK_ROUTES,
    DecisionQuestion,
    DecisionResponse,
    GatewayError,
    GatewayErrorKind,
    GatewayRequestOptions,
    GatewayResult,
    GatewayRuntimeConfig,
    TaskKind,
    TaskPriority,
    TaskRouteConfig,
    estimate_cost_usd,
    validate_decisions_response,
)

logger = logging.getLogger("laterbox_gateway")


def _extract_gemini_text(payload: Dict[str, Any]) -> str:
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    first = candidates[0] if isinstance(candidates[0], dict) else {}
    content = first.get("content") if isinstance(first.get("content"), dict) else {}
    parts = content.get("parts")
    if not isinstance(parts, list):
        return ""
    return "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict) and not p.get("thought"))


def _extract_gemini_usage(payload: Dict[str, Any]) -> Tuple[int, int, int]:
    meta = payload.get("usageMetadata")
    if not isinstance(meta, dict):
        return 0, 0, 0
    in_tok = int(meta.get("promptTokenCount") or 0)
    out_tok = int(meta.get("candidatesTokenCount") or 0) + int(meta.get("thoughtsTokenCount") or 0)
    cached_tok = int(meta.get("cachedContentTokenCount") or 0)
    return max(0, in_tok), max(0, out_tok), max(0, cached_tok)


def _extract_decision_usage(payload: Dict[str, Any]) -> Tuple[int, int, int]:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return 0, 0, 0
    in_tok = int(usage.get("total_input_tokens") or usage.get("input_tokens") or 0)
    out_tok = int(usage.get("total_output_tokens") or 0)
    return max(0, in_tok), max(0, out_tok), 0


def _strip_json_fences(raw: str) -> str:
    clean = (raw or "").strip()
    if clean.startswith("```"):
        lines = clean.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        clean = "\n".join(lines).strip()
    return clean


def _summarize_json_schema_node(
    node: Dict[str, Any],
    defs: Dict[str, Any],
    depth: int = 0,
    visited_refs: frozenset[str] = frozenset(),
) -> Any:
    if depth > 4 or not isinstance(node, dict):
        return "any"
    if "$ref" in node and isinstance(node["$ref"], str):
        ref_name = node["$ref"].rsplit("/", 1)[-1]
        if ref_name in visited_refs:
            return "any"
        target = defs.get(ref_name)
        if isinstance(target, dict):
            return _summarize_json_schema_node(target, defs, depth, visited_refs | {ref_name})
    if "anyOf" in node and isinstance(node["anyOf"], list):
        non_null = [sub for sub in node["anyOf"] if not (isinstance(sub, dict) and sub.get("type") == "null")]
        if len(non_null) == 1 and isinstance(non_null[0], dict):
            inner = _summarize_json_schema_node(non_null[0], defs, depth, visited_refs)
            return f"{inner} | null" if isinstance(inner, str) else inner
        return "any"
    typ = node.get("type")
    if typ == "object":
        props = node.get("properties")
        if isinstance(props, dict) and props:
            return {
                k: _summarize_json_schema_node(v, defs, depth + 1, visited_refs)
                for k, v in props.items()
            }
        addl = node.get("additionalProperties")
        if isinstance(addl, dict):
            val_t = _summarize_json_schema_node(addl, defs, depth + 1, visited_refs)
            return {"<key>": val_t}
        return "<object>"
    if typ == "array":
        items = node.get("items")
        inner = _summarize_json_schema_node(items, defs, depth + 1, visited_refs) if isinstance(items, dict) else "any"
        return [inner]
    if typ in ("string", "number", "integer", "boolean"):
        return typ
    return "any"


def _contains_open_object_placeholder(node: Any) -> bool:
    if node == "<object>":
        return True
    if isinstance(node, dict):
        if "<key>" in node:
            return True
        return any(_contains_open_object_placeholder(v) for v in node.values())
    if isinstance(node, list):
        return any(_contains_open_object_placeholder(v) for v in node)
    return False


def _build_compact_json_schema_contract(schema_model: Type[BaseModel]) -> str:
    try:
        schema = schema_model.model_json_schema()
        defs = schema.get("$defs") if isinstance(schema.get("$defs"), dict) else {}
        shape = _summarize_json_schema_node(schema, defs, 0)
        compact = json.dumps(shape, ensure_ascii=False, separators=(",", ":"))
        if _contains_open_object_placeholder(shape):
            return (
                "Return ONLY a single valid JSON object (no markdown fences or commentary) "
                'following this schema (for fields marked "<object>" or {"<key>":...}, '
                f"use the inner keys specified in the prompt): {compact}"
            )
        return (
            "Return ONLY a single valid JSON object (no markdown fences or commentary) "
            f"matching these exact keys and types: {compact}"
        )
    except Exception:
        return "Return ONLY a single valid JSON object (no markdown fences or commentary)."


class ModelGateway:
    """Thread- and async-safe central orchestration gateway across Laterbox AI and EI 2.0 workloads."""

    _CACHE_MAX_ENTRIES = 512

    def __init__(
        self,
        *,
        adapter: Optional[ProviderAdapter] = None,
        usage: Optional[UsageLedger] = None,
        policy_loader: Optional[Callable[[], GatewayRuntimeConfig]] = None,
    ) -> None:
        self._adapters: Dict[str, ProviderAdapter] = {
            "google_gemini": adapter or GeminiRestAdapter(),
        }
        self._policy_loader = policy_loader
        self._lock = threading.RLock()
        self._async_semaphores: Dict[Any, Any] = {}
        self._inflight_reserved_tokens: int = 0
        self._cache: "OrderedDict[str, Tuple[float, Any]]" = OrderedDict()
        self._inflight: Dict[str, asyncio.Future[Any]] = {}

        # Circuit breakers and shared project quota cooldown
        self._model_failures: Dict[str, int] = {}
        self._model_open_until: Dict[str, float] = {}
        self._quota_streaks: Dict[str, int] = {}
        self.usage = usage if usage is not None else UsageLedger()
        self._project_quota_open_until: float = 0.0

        # Usage and operational counters
        self._day_key: str = self._current_day_key()
        self._month_key: str = self._current_month_key()
        self._daily_requests: int = 0
        self._daily_tokens: int = 0
        self._daily_cost_usd: float = 0.0
        self._monthly_tokens: int = 0
        self._monthly_cost_usd: float = 0.0
        self._cache_hits: int = 0
        self._cache_misses: int = 0
        self._model_stats: Dict[str, Dict[str, Any]] = {}
        self._error_counts: Dict[str, int] = {}
        self._task_counts: Dict[str, int] = {}
        self._task_error_counts: Dict[str, int] = {}
        self._task_costs: Dict[str, float] = {}
        self._fallback_counts: Dict[str, int] = {}

    @staticmethod
    def _current_day_key() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    @staticmethod
    def _current_month_key() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m")

    def register_adapter(self, provider_id: str, adapter: ProviderAdapter) -> None:
        with self._lock:
            self._adapters[provider_id] = adapter

    def get_policy(self) -> GatewayRuntimeConfig:
        if self._policy_loader is not None:
            try:
                loaded = self._policy_loader()
                if loaded is not None:
                    return loaded
            except Exception:
                pass
        return _load_policy_from_remote_config()

    def _roll_periods_if_needed_locked(self) -> None:
        dkey = self._current_day_key()
        mkey = self._current_month_key()
        if dkey != self._day_key:
            self._day_key = dkey
            self._daily_requests = 0
            self._daily_tokens = 0
            self._daily_cost_usd = 0.0
            self._task_counts.clear()
            self._task_error_counts.clear()
            self._task_costs.clear()
            self._fallback_counts.clear()
            self._error_counts.clear()
            self._model_stats.clear()
            self._quota_streaks.clear()
            self._cache_hits = 0
            self._cache_misses = 0
        if mkey != self._month_key:
            self._month_key = mkey
            self._monthly_tokens = 0
            self._monthly_cost_usd = 0.0

    def _resolve_route(self, task: TaskKind, policy: GatewayRuntimeConfig) -> TaskRouteConfig:
        override = policy.taskRoutes.get(task)
        if override is not None:
            return override
        return DEFAULT_TASK_ROUTES.get(
            task,
            TaskRouteConfig(primaryModel="gemini-3.5-flash-lite", fallbackModels=[], timeoutSec=15.0),
        )

    def _candidate_models(self, task: TaskKind, policy: GatewayRuntimeConfig) -> List[str]:
        route = self._resolve_route(task, policy)
        disabled = set(policy.disabledModels or [])
        out: List[str] = []
        for m in [route.primaryModel, *route.fallbackModels]:
            clean = (m or "").strip()
            if clean and clean not in disabled and clean not in out:
                out.append(clean)
        return out

    def admit_attempt(self, model: str, feature: str, *, background: bool) -> bool:
        try:
            return self.usage.admit(model, feature, background=background)
        except sqlite3.Error:
            logger.exception("Model usage ledger unavailable")
            return not background

    def _get_semaphore(self, key: str, limit: int) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        safe_limit = max(1, limit)
        sem_key = (id(loop), key, safe_limit)
        with self._lock:
            for old_key in [k for k, (lp, _s) in list(self._async_semaphores.items()) if getattr(lp, "is_closed", lambda: False)()]:
                self._async_semaphores.pop(old_key, None)
            existing = self._async_semaphores.get(sem_key)
            if existing is not None and existing[0] is loop:
                return existing[1]
            sem = asyncio.Semaphore(safe_limit)
            self._async_semaphores[sem_key] = (loop, sem)
            return sem

    def _reserve_budget(self, options: GatewayRequestOptions, policy: GatewayRuntimeConfig) -> int:
        if policy.globalPaused:
            raise GatewayError(
                GatewayErrorKind.GATEWAY_PAUSED,
                policy.pausedReason or "Intelligence Model Gateway is paused by administrator policy.",
                retryable=False,
            )
        reserved = max(0, int(options.budgetReservationTokens or 0))
        with self._lock:
            self._check_gate_and_budget_locked(options, policy)
            if reserved > 0:
                self._inflight_reserved_tokens += reserved
        return reserved

    def _release_budget(self, reserved: int) -> None:
        if reserved > 0:
            with self._lock:
                self._inflight_reserved_tokens = max(0, self._inflight_reserved_tokens - reserved)

    def _check_gate_and_budget(self, options: GatewayRequestOptions, policy: GatewayRuntimeConfig) -> None:
        if policy.globalPaused:
            raise GatewayError(
                GatewayErrorKind.GATEWAY_PAUSED,
                policy.pausedReason or "Intelligence Model Gateway is paused by administrator policy.",
                retryable=False,
            )
        with self._lock:
            self._check_gate_and_budget_locked(options, policy)

    def _check_gate_and_budget_locked(self, options: GatewayRequestOptions, policy: GatewayRuntimeConfig) -> None:
        now = time.monotonic()
        self._roll_periods_if_needed_locked()
        if now < self._project_quota_open_until:
            wait_left = max(1.0, round(self._project_quota_open_until - now, 1))
            raise GatewayError(
                GatewayErrorKind.QUOTA_EXHAUSTED,
                f"Shared provider quota cooldown active ({wait_left}s remaining).",
                status_code=429,
                retryable=False,
                retry_after_sec=wait_left,
            )

        # Background work yields early before consuming the final 20% of daily/monthly budgets
        headroom_factor = 0.80 if options.priority > TaskPriority.USER_FACING else 1.0
        if policy.dailyTokenBudget > 0:
            if (self._daily_tokens + self._inflight_reserved_tokens + options.budgetReservationTokens) >= (policy.dailyTokenBudget * headroom_factor):
                raise GatewayError(
                    GatewayErrorKind.QUOTA_EXHAUSTED,
                    "Daily token budget reached.",
                    status_code=429,
                    retryable=False,
                )
        if policy.monthlyCostBudgetUsd > 0:
            if self._monthly_cost_usd >= (policy.monthlyCostBudgetUsd * headroom_factor):
                raise GatewayError(
                    GatewayErrorKind.QUOTA_EXHAUSTED,
                    "Monthly Gateway cost budget reached.",
                    status_code=429,
                    retryable=False,
                )

    def _is_circuit_open(self, model: str) -> bool:
        now = time.monotonic()
        with self._lock:
            until = self._model_open_until.get(model, 0.0)
            if now < until:
                return True
            if until > 0.0:
                self._model_open_until.pop(model, None)
                self._model_failures[model] = 0
            return False

    def _record_success(
        self,
        *,
        task: str,
        model: str,
        latency_ms: int,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int,
    ) -> float:
        cost = estimate_cost_usd(
            model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
        )
        with self._lock:
            self._roll_periods_if_needed_locked()
            self._model_failures[model] = 0
            self._model_open_until.pop(model, None)
            self._quota_streaks.pop(model, None)
            self._daily_requests += 1
            tot_tok = input_tokens + output_tokens
            self._daily_tokens += tot_tok
            self._monthly_tokens += tot_tok
            self._daily_cost_usd = round(self._daily_cost_usd + cost, 6)
            self._monthly_cost_usd = round(self._monthly_cost_usd + cost, 6)
            self._task_counts[task] = self._task_counts.get(task, 0) + 1
            self._task_costs[task] = round(self._task_costs.get(task, 0.0) + cost, 6)

            ms = self._model_stats.setdefault(
                model,
                {
                    "requests": 0,
                    "errors": 0,
                    "inputTokens": 0,
                    "outputTokens": 0,
                    "cachedTokens": 0,
                    "estimatedCostUsd": 0.0,
                    "totalLatencyMs": 0,
                },
            )
            ms["requests"] += 1
            ms["inputTokens"] += input_tokens
            ms["outputTokens"] += output_tokens
            ms["cachedTokens"] += cached_tokens
            ms["estimatedCostUsd"] = round(ms["estimatedCostUsd"] + cost, 6)
            ms["totalLatencyMs"] += latency_ms
        return cost

    def _record_billed_tokens_without_request(
        self,
        *,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
    ) -> None:
        if input_tokens <= 0 and output_tokens <= 0 and cached_tokens <= 0:
            return
        cost = estimate_cost_usd(
            model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
        )
        with self._lock:
            self._roll_periods_if_needed_locked()
            tot_tok = input_tokens + output_tokens
            self._daily_tokens += tot_tok
            self._monthly_tokens += tot_tok
            self._daily_cost_usd = round(self._daily_cost_usd + cost, 6)
            self._monthly_cost_usd = round(self._monthly_cost_usd + cost, 6)
            ms = self._model_stats.setdefault(
                model,
                {
                    "requests": 0,
                    "errors": 0,
                    "inputTokens": 0,
                    "outputTokens": 0,
                    "cachedTokens": 0,
                    "estimatedCostUsd": 0.0,
                    "totalLatencyMs": 0,
                },
            )
            ms["inputTokens"] += input_tokens
            ms["outputTokens"] += output_tokens
            ms["cachedTokens"] += cached_tokens
            ms["estimatedCostUsd"] = round(ms["estimatedCostUsd"] + cost, 6)

    def _seconds_until_pacific_midnight(self, now_utc: Optional[datetime] = None) -> float:
        la = ZoneInfo("America/Los_Angeles")
        current_utc = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
        now_la = current_utc.astimezone(la)
        next_date = now_la.date() + timedelta(days=1)
        next_midnight_la = datetime(next_date.year, next_date.month, next_date.day, tzinfo=la)
        remaining = (next_midnight_la.astimezone(timezone.utc) - current_utc).total_seconds()
        return max(1.0, remaining)

    def _record_failure(
        self,
        model: Optional[str],
        err: GatewayError,
        policy: GatewayRuntimeConfig,
        task: Optional[str] = None,
    ) -> None:
        now = time.monotonic()
        daily_exhausted_cooldown = 0.0
        if err.kind == GatewayErrorKind.QUOTA_EXHAUSTED and model:
            try:
                bucket = "gemini-3.5-flash-lite" if model == "gemini-flash-lite-latest" else model
                usage_entry = self.usage.summary().get(bucket)
                if (
                    isinstance(usage_entry, dict)
                    and isinstance(usage_entry.get("dailyLimit"), int)
                    and usage_entry["dailyLimit"] > 0
                    and int(usage_entry.get("attempts") or 0) >= usage_entry["dailyLimit"]
                ):
                    daily_exhausted_cooldown = self._seconds_until_pacific_midnight()
            except sqlite3.Error:
                pass
        with self._lock:
            self._roll_periods_if_needed_locked()
            key = err.kind.value
            self._error_counts[key] = self._error_counts.get(key, 0) + 1
            if task:
                self._task_error_counts[task] = self._task_error_counts.get(task, 0) + 1
            if model:
                ms = self._model_stats.setdefault(
                    model,
                    {
                        "requests": 0,
                        "errors": 0,
                        "inputTokens": 0,
                        "outputTokens": 0,
                        "cachedTokens": 0,
                        "estimatedCostUsd": 0.0,
                        "totalLatencyMs": 0,
                    },
                )
                ms["errors"] += 1

            if err.kind == GatewayErrorKind.QUOTA_EXHAUSTED:
                base_cooldown = max(float(err.retry_after_sec or 0.0), float(policy.projectQuotaCooldownSec or 20.0))
                if model:
                    # Only increment streak once per cooldown window so concurrent 429 bursts
                    # do not immediately jump straight to the 900s maximum cap.
                    if self._model_open_until.get(model, 0.0) <= now:
                        streak = self._quota_streaks.get(model, 0) + 1
                        self._quota_streaks[model] = streak
                    else:
                        streak = max(1, self._quota_streaks.get(model, 1))
                    # Escalate sustained quota exhaustion (up to 15 min) or until Pacific midnight
                    # when the local ledger confirms daily RPD exhaustion so models stop being re-probed.
                    escalated = max(
                        daily_exhausted_cooldown,
                        min(900.0, max(base_cooldown, 120.0 * (2 ** min(streak - 1, 3)))),
                    )
                    self._model_open_until[model] = max(self._model_open_until.get(model, 0.0), now + escalated)
                    # A quota response tied to a model says nothing about siblings.
                    # Only an explicitly unscoped quota failure may pause the project.
                else:
                    self._project_quota_open_until = max(self._project_quota_open_until, now + max(base_cooldown, 120.0))
            elif model and err.kind in (
                GatewayErrorKind.RATE_LIMITED,
                GatewayErrorKind.SERVER_ERROR,
                GatewayErrorKind.TIMEOUT,
                GatewayErrorKind.CONNECTION_ERROR,
                GatewayErrorKind.AUTH_FAILED,
            ):
                fails = self._model_failures.get(model, 0) + 1
                self._model_failures[model] = fails
                if fails >= policy.circuitFailureThreshold or err.kind == GatewayErrorKind.AUTH_FAILED:
                    self._model_open_until[model] = max(
                        self._model_open_until.get(model, 0.0),
                        now + policy.circuitCooldownSec,
                    )

    def _cache_get(self, key: Optional[str]) -> Optional[Any]:
        if not key:
            return None
        now = time.monotonic()
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                self._cache.pop(key, None)
                return None
            self._cache.move_to_end(key)
            self._cache_hits += 1
            return value

    def _cache_put(self, key: Optional[str], ttl_sec: float, value: Any) -> None:
        if not key or ttl_sec <= 0.0:
            return
        with self._lock:
            self._cache[key] = (time.monotonic() + ttl_sec, value)
            self._cache.move_to_end(key)
            while len(self._cache) > self._CACHE_MAX_ENTRIES:
                self._cache.popitem(last=False)

    @staticmethod
    def make_cache_key(prefix: str, payload: Any) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        return f"{prefix}:{digest}"

    @staticmethod
    def _is_model_fallback_invalid_request(exc: GatewayError) -> bool:
        if exc.kind != GatewayErrorKind.INVALID_REQUEST:
            return False
        if exc.status_code == 404:
            return True
        if exc.status_code == 400:
            msg_lower = (exc.message or "").lower()
            if "thinking" in msg_lower or "not found" in msg_lower or "not supported for" in msg_lower:
                return True
        return False

    async def _run_with_singleflight(self, dedupe_key: Optional[str], coro_factory):
        if not dedupe_key:
            return await coro_factory()
        loop = asyncio.get_running_loop()
        loop_key = (id(loop), dedupe_key)
        with self._lock:
            existing = self._inflight.get(loop_key)
            if existing is None or existing.done():
                task: asyncio.Task[Any] = loop.create_task(coro_factory())

                def _cleanup(t: asyncio.Task[Any]) -> None:
                    if not t.cancelled():
                        t.exception()
                    with self._lock:
                        if self._inflight.get(loop_key) is t:
                            self._inflight.pop(loop_key, None)

                task.add_done_callback(_cleanup)
                self._inflight[loop_key] = task
            else:
                task = existing
        # Shield every caller so one caller disconnecting/cancelling does not cancel coalesced followers.
        return await asyncio.shield(task)

    async def generate_structured(
        self,
        *,
        options: GatewayRequestOptions,
        contents: List[Dict[str, Any]],
        system_instruction: Optional[str] = None,
        response_schema_model: Optional[Type[BaseModel]] = None,
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
        thinking_level: Optional[str] = None,
        provider_id: str = "google_gemini",
    ) -> GatewayResult:
        """Executes a structured JSON or text generation call with fallback, caching, retries, and metrics."""
        cached = self._cache_get(options.cacheKey)
        if cached is not None:
            if isinstance(cached, GatewayResult):
                return cached.model_copy(update={"cached": True})
            return cached

        if options.cacheKey:
            with self._lock:
                self._cache_misses += 1

        async def _execute() -> GatewayResult:
            policy = self.get_policy()
            reserved_tokens = self._reserve_budget(options, policy)
            try:
                adapter = self._adapters.get(provider_id)
                if adapter is None or not adapter.is_configured():
                    err = GatewayError(
                        GatewayErrorKind.NOT_CONFIGURED,
                        "Model provider key is not configured.",
                        retryable=False,
                        provider=provider_id,
                    )
                    self._record_failure(None, err, policy, task=options.task)
                    raise err

                models = self._candidate_models(options.task, policy)
                if not models:
                    err = GatewayError(
                        GatewayErrorKind.MODEL_DISABLED,
                        f"No enabled models configured for task '{options.task}'.",
                        retryable=False,
                        provider=provider_id,
                    )
                    self._record_failure(None, err, policy, task=options.task)
                    raise err

                route = self._resolve_route(options.task, policy)
                sem = self._get_semaphore(f"task:{options.task}", route.maxConcurrency)
                effective_thinking = thinking_level if thinking_level is not None else route.thinkingLevel

                gen_cfg: Dict[str, Any] = {
                    "temperature": temperature,
                    "maxOutputTokens": max_output_tokens,
                }
                if response_schema_model is not None:
                    gen_cfg["responseMimeType"] = "application/json"

                payload: Dict[str, Any] = {
                    "contents": contents,
                    "generationConfig": gen_cfg,
                }
                effective_system_instruction = (system_instruction or "").strip()
                if response_schema_model is not None:
                    schema_contract = _build_compact_json_schema_contract(response_schema_model)
                    if effective_system_instruction:
                        effective_system_instruction = f"{effective_system_instruction}\n\n{schema_contract}"
                    else:
                        effective_system_instruction = schema_contract
                if effective_system_instruction:
                    payload["system_instruction"] = {"parts": [{"text": effective_system_instruction}]}
                if getattr(options, "useGoogleSearchGrounding", False) and policy.catalogWebSearchGroundingEnabled:
                    payload["tools"] = [{"google_search": {}}]

                last_err: Optional[GatewayError] = None
                primary_attempted = models[0]
                attempt_errors: List[str] = []
                schema_mismatch_count = 0
                wall_deadline_mono = (
                    time.monotonic() + max(route.timeoutSec * 2.2, 22.0)
                    if options.priority == TaskPriority.USER_FACING or options.enforceWallClockDeadline
                    else None
                )

                def _wall_timeout_error() -> GatewayError:
                    return GatewayError(
                        GatewayErrorKind.TIMEOUT,
                        "User-facing gateway wall-clock budget exhausted.",
                        retryable=False,
                        provider=provider_id,
                    )

                def _wall_expired_on_timeout(started: float, call_timeout: float) -> bool:
                    if wall_deadline_mono is None:
                        return False
                    now = time.monotonic()
                    budget_truncated = call_timeout < route.timeoutSec
                    return wall_deadline_mono - now < 1.5 or (
                        budget_truncated and now - started >= max(0.0, call_timeout - 0.5)
                    )

                acquired_sem = False
                if wall_deadline_mono is not None:
                    sem_wait_budget = wall_deadline_mono - time.monotonic()
                    if sem_wait_budget <= 0:
                        err = _wall_timeout_error()
                        self._record_failure(None, err, policy, task=options.task)
                        raise err
                    try:
                        await asyncio.wait_for(sem.acquire(), timeout=sem_wait_budget)
                        acquired_sem = True
                    except (asyncio.TimeoutError, TimeoutError) as exc:
                        err = _wall_timeout_error()
                        self._record_failure(None, err, policy, task=options.task)
                        raise err from exc
                else:
                    await sem.acquire()
                    acquired_sem = True

                wall_budget_exhausted = False
                try:
                    for idx, model in enumerate(models):
                        now_loop = time.monotonic()
                        if wall_deadline_mono is not None and (wall_deadline_mono - now_loop) < 1.5:
                            if last_err is None:
                                last_err = _wall_timeout_error()
                                self._record_failure(None, last_err, policy, task=options.task)
                            attempt_errors.append(f"{model}:WALL_BUDGET_EXHAUSTED")
                            break
                        if now_loop < self._project_quota_open_until:
                            wait_left = max(1.0, round(self._project_quota_open_until - now_loop, 1))
                            last_err = GatewayError(
                                GatewayErrorKind.QUOTA_EXHAUSTED,
                                f"Shared provider quota cooldown active ({wait_left}s remaining).",
                                status_code=429,
                                retryable=False,
                                retry_after_sec=wait_left,
                                provider=provider_id,
                            )
                            attempt_errors.append(f"{model}:PROJECT_QUOTA_COOLDOWN")
                            break
                        if self._is_circuit_open(model):
                            last_err = GatewayError(
                                GatewayErrorKind.CIRCUIT_OPEN,
                                f"Circuit breaker open for model '{model}'.",
                                model=model,
                                provider=provider_id,
                            )
                            attempt_errors.append(f"{model}:CIRCUIT_OPEN")
                            continue

                        model_payload = dict(payload)
                        model_gen_cfg = dict(gen_cfg)
                        if effective_thinking and (model.startswith("gemini-3") or model.startswith("gemini-4")):
                            model_gen_cfg["thinkingConfig"] = {"thinkingLevel": effective_thinking}
                        model_payload["generationConfig"] = model_gen_cfg

                        attempts = 1 + max(0, policy.maxRetriesPerModel)
                        for attempt in range(attempts):
                            if wall_deadline_mono is not None:
                                remaining_before_admit = wall_deadline_mono - time.monotonic()
                                if remaining_before_admit < 1.5:
                                    if last_err is None:
                                        last_err = _wall_timeout_error()
                                        self._record_failure(None, last_err, policy, task=options.task)
                                    attempt_errors.append(f"{model}:WALL_BUDGET_EXHAUSTED")
                                    wall_budget_exhausted = True
                                    break
                                try:
                                    admitted = await asyncio.wait_for(
                                        asyncio.to_thread(
                                            self.admit_attempt,
                                            model,
                                            options.task,
                                            background=options.priority > TaskPriority.USER_FACING,
                                        ),
                                        timeout=remaining_before_admit,
                                    )
                                except (asyncio.TimeoutError, TimeoutError):
                                    timeout_err = _wall_timeout_error()
                                    self._record_failure(None, timeout_err, policy, task=options.task)
                                    last_err = timeout_err
                                    attempt_errors.append(f"{model}:WALL_BUDGET_EXHAUSTED")
                                    wall_budget_exhausted = True
                                    break
                            else:
                                admitted = await asyncio.to_thread(
                                    self.admit_attempt,
                                    model,
                                    options.task,
                                    background=options.priority > TaskPriority.USER_FACING,
                                )
                            if not admitted:
                                last_err = GatewayError(
                                    GatewayErrorKind.RATE_LIMITED, "Background capacity reserved for interactive requests.",
                                    status_code=429, model=model,
                                )
                                break
                            call_timeout = route.timeoutSec
                            if wall_deadline_mono is not None:
                                remaining_after_admit = wall_deadline_mono - time.monotonic()
                                if remaining_after_admit < 1.5:
                                    if last_err is None:
                                        last_err = _wall_timeout_error()
                                        self._record_failure(None, last_err, policy, task=options.task)
                                    attempt_errors.append(f"{model}:WALL_BUDGET_EXHAUSTED")
                                    wall_budget_exhausted = True
                                    break
                                call_timeout = min(route.timeoutSec, remaining_after_admit)
                            started = time.monotonic()
                            try:
                                if wall_deadline_mono is not None:
                                    raw = await asyncio.wait_for(
                                        adapter.generate_content(
                                            model=model,
                                            payload=model_payload,
                                            timeout_sec=call_timeout,
                                        ),
                                        timeout=call_timeout,
                                    )
                                else:
                                    raw = await adapter.generate_content(
                                        model=model,
                                        payload=model_payload,
                                        timeout_sec=call_timeout,
                                    )
                                latency_ms = int((time.monotonic() - started) * 1000)
                                text = _extract_gemini_text(raw)
                                in_tok, out_tok, cached_tok = _extract_gemini_usage(raw)

                                parsed_obj: Any = None
                                if response_schema_model is not None:
                                    cleaned = _strip_json_fences(text)
                                    try:
                                        raw_json = json.loads(cleaned)
                                        validated = response_schema_model.model_validate(raw_json)
                                        parsed_obj = validated.model_dump(mode="json")
                                    except Exception as exc:
                                        schema_err = GatewayError(
                                            GatewayErrorKind.SCHEMA_MISMATCH,
                                            f"Model '{model}' output failed schema validation: {type(exc).__name__}",
                                            retryable=False,
                                            model=model,
                                            provider=provider_id,
                                        )
                                        self._record_billed_tokens_without_request(
                                            model=model,
                                            input_tokens=in_tok,
                                            output_tokens=out_tok,
                                            cached_tokens=cached_tok,
                                        )
                                        self._record_failure(model, schema_err, policy, task=options.task)
                                        last_err = schema_err
                                        attempt_errors.append(f"{model}:SCHEMA_MISMATCH")
                                        schema_mismatch_count += 1
                                        break

                                used_fallback = idx > 0
                                if used_fallback:
                                    with self._lock:
                                        self._fallback_counts[options.task] = self._fallback_counts.get(options.task, 0) + 1

                                cost = self._record_success(
                                    task=options.task,
                                    model=model,
                                    latency_ms=latency_ms,
                                    input_tokens=in_tok,
                                    output_tokens=out_tok,
                                    cached_tokens=cached_tok,
                                )
                                result = GatewayResult(
                                    provider=provider_id,
                                    model=model,
                                    task=options.task,
                                    primaryModelAttempted=primary_attempted,
                                    fallbackUsed=used_fallback,
                                    attemptErrors=attempt_errors,
                                    cached=False,
                                    latencyMs=latency_ms,
                                    inputTokens=in_tok,
                                    outputTokens=out_tok,
                                    cachedTokens=cached_tok,
                                    estimatedCostUsd=cost,
                                    text=text,
                                    parsedJson=parsed_obj,
                                    rawPayload=raw if (response_schema_model is None or options.useGoogleSearchGrounding) else None,
                                )
                                self._cache_put(options.cacheKey, options.cacheTtlSec, result)
                                return result

                            except asyncio.CancelledError:
                                raise
                            except (asyncio.TimeoutError, TimeoutError):
                                wall_expired = _wall_expired_on_timeout(started, call_timeout)
                                timeout_err = GatewayError(
                                    GatewayErrorKind.TIMEOUT,
                                    (
                                        "User-facing gateway wall-clock budget exhausted."
                                        if wall_expired
                                        else f"Upstream model timed out after {round(call_timeout, 2)}s."
                                    ),
                                    retryable=not wall_expired,
                                    model=model,
                                    provider=provider_id,
                                )
                                failure_model = None if wall_expired and call_timeout < route.timeoutSec else model
                                self._record_failure(failure_model, timeout_err, policy, task=options.task)
                                last_err = timeout_err
                                attempt_errors.append(
                                    f"{model}:{'WALL_BUDGET_EXHAUSTED' if wall_expired else timeout_err.kind.value}"
                                )
                                if wall_expired:
                                    wall_budget_exhausted = True
                                    break
                                if timeout_err.retryable and attempt + 1 < attempts:
                                    base_delay = 0.35 * (2**attempt)
                                    sleep_sec = min(4.0, base_delay + random.uniform(0.05, 0.25))
                                    if wall_deadline_mono is not None:
                                        remaining_before_sleep = wall_deadline_mono - time.monotonic()
                                        if remaining_before_sleep < 1.5:
                                            wall_budget_exhausted = True
                                            break
                                        if remaining_before_sleep <= sleep_sec + 1.5:
                                            # Skip same-model retry delay; let the fallback cascade proceed.
                                            break
                                    await asyncio.sleep(sleep_sec)
                                    continue
                                break
                            except GatewayError as exc:
                                if exc.kind == GatewayErrorKind.TIMEOUT:
                                    wall_expired = _wall_expired_on_timeout(started, call_timeout)
                                    failure_model = None if wall_expired and call_timeout < route.timeoutSec else model
                                    err_to_record = (
                                        GatewayError(
                                            GatewayErrorKind.TIMEOUT,
                                            "User-facing gateway wall-clock budget exhausted.",
                                            retryable=False,
                                            model=model,
                                            provider=provider_id,
                                        )
                                        if wall_expired
                                        else exc
                                    )
                                    self._record_failure(failure_model, err_to_record, policy, task=options.task)
                                    last_err = err_to_record
                                    attempt_errors.append(
                                        f"{model}:{'WALL_BUDGET_EXHAUSTED' if wall_expired else err_to_record.kind.value}"
                                    )
                                    if wall_expired:
                                        wall_budget_exhausted = True
                                        break
                                    if err_to_record.retryable and attempt + 1 < attempts:
                                        base_delay = err_to_record.retry_after_sec or (0.35 * (2**attempt))
                                        sleep_sec = min(4.0, base_delay + random.uniform(0.05, 0.25))
                                        if wall_deadline_mono is not None:
                                            remaining_before_sleep = wall_deadline_mono - time.monotonic()
                                            if remaining_before_sleep < 1.5:
                                                wall_budget_exhausted = True
                                                break
                                            if remaining_before_sleep <= sleep_sec + 1.5:
                                                break
                                        await asyncio.sleep(sleep_sec)
                                        continue
                                    break
                                self._record_failure(model, exc, policy, task=options.task)
                                last_err = exc
                                attempt_errors.append(f"{model}:{exc.kind.value}")
                                if self._is_model_fallback_invalid_request(exc):
                                    # Model unavailable/sunset (404) or rejects model-specific option (e.g. thinkingConfig):
                                    # advance to the next configured fallback model rather than aborting the chain.
                                    break
                                if exc.kind in (
                                    GatewayErrorKind.INVALID_REQUEST,
                                    GatewayErrorKind.AUTH_FAILED,
                                    GatewayErrorKind.SAFETY_BLOCKED,
                                    GatewayErrorKind.NOT_CONFIGURED,
                                ):
                                    raise exc
                                if exc.kind == GatewayErrorKind.SCHEMA_MISMATCH:
                                    schema_mismatch_count += 1
                                    break
                                if exc.kind == GatewayErrorKind.QUOTA_EXHAUSTED:
                                    # Break out of same-model retries so configured fallbackModels (if any) can run
                                    break
                                if exc.retryable and attempt + 1 < attempts:
                                    base_delay = exc.retry_after_sec or (0.35 * (2**attempt))
                                    sleep_sec = min(4.0, base_delay + random.uniform(0.05, 0.25))
                                    if wall_deadline_mono is not None:
                                        remaining_before_sleep = wall_deadline_mono - time.monotonic()
                                        if remaining_before_sleep < 1.5:
                                            wall_budget_exhausted = True
                                            break
                                        if remaining_before_sleep <= sleep_sec + 1.5:
                                            # Skip same-model retry delay; let the fallback cascade proceed.
                                            break
                                    await asyncio.sleep(sleep_sec)
                                    continue
                                break
                        # Cap schema-mismatch fallbacks so malformed responses never cascade through
                        # every fallback model, burning tokens and tripping quota breakers.
                        if wall_budget_exhausted or schema_mismatch_count >= 2:
                            break
                finally:
                    if acquired_sem:
                        sem.release()

                if last_err is not None:
                    raise last_err
                raise GatewayError(GatewayErrorKind.UNKNOWN, "All gateway model attempts failed.")
            finally:
                self._release_budget(reserved_tokens)

        return await self._run_with_singleflight(options.idempotencyKey or options.cacheKey, _execute)

    async def decide(
        self,
        *,
        options: GatewayRequestOptions,
        shared_input: Any,
        questions: Dict[str, DecisionQuestion],
        provider_id: str = "google_gemini",
    ) -> DecisionResponse:
        """Executes a Gemini Decision 1 request via `POST /v1beta/decisions` with strict contract validation."""
        if not questions or len(questions) > 1000:
            raise GatewayError(
                GatewayErrorKind.INVALID_REQUEST,
                "Decisions API requires between 1 and 1000 questions.",
                retryable=False,
                model="gemini-decision-1",
            )

        cached = self._cache_get(options.cacheKey)
        if cached is not None and isinstance(cached, DecisionResponse):
            return cached.model_copy(update={"cached": True})
        if options.cacheKey:
            with self._lock:
                self._cache_misses += 1

        async def _execute() -> DecisionResponse:
            policy = self.get_policy()
            self._check_gate_and_budget(options, policy)
            adapter = self._adapters.get(provider_id)
            if adapter is None or not adapter.is_configured():
                err = GatewayError(
                    GatewayErrorKind.NOT_CONFIGURED,
                    "Model provider key is not configured.",
                    retryable=False,
                    model="gemini-decision-1",
                    provider=provider_id,
                )
                self._record_failure(None, err, policy, task=options.task)
                raise err

            models = self._candidate_models(options.task, policy) or ["gemini-decision-1"]
            if not models:
                err = GatewayError(
                    GatewayErrorKind.MODEL_DISABLED,
                    f"No enabled models configured for task '{options.task}'.",
                    retryable=False,
                    provider=provider_id,
                )
                self._record_failure(None, err, policy, task=options.task)
                raise err

            route = self._resolve_route(options.task, policy)
            sem = self._get_semaphore(f"task:{options.task}", route.maxConcurrency)
            serialized_questions = {
                key: q.model_dump(mode="json", exclude_none=True)
                for key, q in questions.items()
            }
            req_payload = {
                "input": shared_input,
                "questions": serialized_questions,
            }

            last_err: Optional[GatewayError] = None
            attempts = 1 + max(0, policy.maxRetriesPerModel)
            wall_deadline_mono = (
                time.monotonic() + max(route.timeoutSec * 2.0, 10.0)
                if options.priority == TaskPriority.USER_FACING or options.enforceWallClockDeadline
                else None
            )
            async with sem:
                wall_budget_exhausted = False
                for idx, model in enumerate(models):
                    now_loop = time.monotonic()
                    if wall_deadline_mono is not None and (wall_deadline_mono - now_loop) < 1.5:
                        last_err = last_err or GatewayError(
                            GatewayErrorKind.TIMEOUT,
                            f"Decision wall-clock budget exhausted for task '{options.task}'.",
                            retryable=False,
                            provider=provider_id,
                        )
                        break
                    if now_loop < self._project_quota_open_until:
                        wait_left = max(1.0, round(self._project_quota_open_until - now_loop, 1))
                        last_err = GatewayError(
                            GatewayErrorKind.QUOTA_EXHAUSTED,
                            f"Shared provider quota cooldown active ({wait_left}s remaining).",
                            status_code=429,
                            retryable=False,
                            retry_after_sec=wait_left,
                            provider=provider_id,
                        )
                        break
                    if model in (policy.disabledModels or []):
                        last_err = GatewayError(
                            GatewayErrorKind.MODEL_DISABLED,
                            f"Model '{model}' is disabled by administrator policy.",
                            retryable=False,
                            model=model,
                            provider=provider_id,
                        )
                        continue
                    if self._is_circuit_open(model):
                        last_err = GatewayError(
                            GatewayErrorKind.CIRCUIT_OPEN,
                            f"Circuit breaker open for model '{model}'.",
                            model=model,
                            provider=provider_id,
                        )
                        continue

                    for attempt in range(attempts):
                        call_timeout = route.timeoutSec
                        if wall_deadline_mono is not None:
                            rem = wall_deadline_mono - time.monotonic()
                            if rem < 1.5:
                                wall_budget_exhausted = True
                                last_err = last_err or GatewayError(
                                    GatewayErrorKind.TIMEOUT,
                                    f"Decision wall-clock budget exhausted for task '{options.task}'.",
                                    retryable=False,
                                    model=model,
                                    provider=provider_id,
                                )
                                break
                            call_timeout = min(route.timeoutSec, max(1.5, rem))
                        if not await asyncio.to_thread(
                            self.admit_attempt, model, options.task,
                            background=options.priority > TaskPriority.USER_FACING,
                        ):
                            last_err = GatewayError(
                                GatewayErrorKind.RATE_LIMITED, "Background capacity reserved for interactive requests.",
                                status_code=429, model=model,
                            )
                            break
                        started = time.monotonic()
                        try:
                            raw = await adapter.decide(
                                model=model,
                                payload=req_payload,
                                timeout_sec=call_timeout,
                            )
                            latency_ms = int((time.monotonic() - started) * 1000)
                            validated = validate_decisions_response(raw, questions, model=model)
                            in_tok, out_tok, cached_tok = _extract_decision_usage(raw)
                            if idx > 0:
                                with self._lock:
                                    self._fallback_counts[options.task] = self._fallback_counts.get(options.task, 0) + 1
                            self._record_success(
                                task=options.task,
                                model=model,
                                latency_ms=latency_ms,
                                input_tokens=in_tok,
                                output_tokens=out_tok,
                                cached_tokens=cached_tok,
                            )
                            final = validated.model_copy(update={"latencyMs": latency_ms, "cached": False})
                            self._cache_put(options.cacheKey, options.cacheTtlSec, final)
                            return final
                        except asyncio.CancelledError:
                            raise
                        except GatewayError as exc:
                            self._record_failure(model, exc, policy, task=options.task)
                            last_err = exc
                            if self._is_model_fallback_invalid_request(exc):
                                break
                            if exc.kind in (
                                GatewayErrorKind.INVALID_REQUEST,
                                GatewayErrorKind.AUTH_FAILED,
                                GatewayErrorKind.SAFETY_BLOCKED,
                                GatewayErrorKind.SCHEMA_MISMATCH,
                                GatewayErrorKind.NOT_CONFIGURED,
                            ):
                                raise exc
                            if exc.kind == GatewayErrorKind.QUOTA_EXHAUSTED:
                                break
                            if exc.retryable and attempt + 1 < attempts:
                                base_delay = exc.retry_after_sec or (0.35 * (2**attempt))
                                sleep_sec = min(3.5, base_delay + random.uniform(0.05, 0.2))
                                if wall_deadline_mono is not None and (wall_deadline_mono - time.monotonic()) <= sleep_sec + 1.5:
                                    wall_budget_exhausted = True
                                    break
                                await asyncio.sleep(sleep_sec)
                                continue
                            break
                    if wall_budget_exhausted:
                        break

            if last_err is not None:
                raise last_err
            raise GatewayError(GatewayErrorKind.UNKNOWN, "Decision request failed.")

        return await self._run_with_singleflight(options.idempotencyKey or options.cacheKey, _execute)

    async def embed_text(
        self,
        *,
        options: GatewayRequestOptions,
        text: str,
        output_dimensionality: Optional[int] = None,
        provider_id: str = "google_gemini",
    ) -> GatewayResult:
        """Generates bounded text embeddings via configured semantic_embedding route (e.g. gemini-embedding-001)."""
        clean_text = (text or "").strip()
        if not clean_text:
            raise GatewayError(
                GatewayErrorKind.INVALID_REQUEST,
                "Cannot embed empty text.",
                retryable=False,
                provider=provider_id,
            )

        cached = self._cache_get(options.cacheKey)
        if cached is not None and isinstance(cached, GatewayResult):
            return cached.model_copy(update={"cached": True})
        if options.cacheKey:
            with self._lock:
                self._cache_misses += 1

        async def _execute() -> GatewayResult:
            policy = self.get_policy()
            self._check_gate_and_budget(options, policy)
            adapter = self._adapters.get(provider_id)
            if adapter is None or not adapter.is_configured():
                err = GatewayError(
                    GatewayErrorKind.NOT_CONFIGURED,
                    "Model provider key is not configured.",
                    retryable=False,
                    provider=provider_id,
                )
                self._record_failure(None, err, policy, task=options.task)
                raise err

            models = self._candidate_models(options.task, policy)
            if not models:
                err = GatewayError(
                    GatewayErrorKind.MODEL_DISABLED,
                    f"No enabled models configured for task '{options.task}'.",
                    retryable=False,
                    provider=provider_id,
                )
                self._record_failure(None, err, policy, task=options.task)
                raise err

            route = self._resolve_route(options.task, policy)
            sem = self._get_semaphore(f"task:{options.task}", route.maxConcurrency)
            dim = int(output_dimensionality or policy.embeddingDimensionality or 256)
            req_payload = {
                "content": {"parts": [{"text": clean_text[:4000]}]},
                "outputDimensionality": dim,
            }

            last_err: Optional[GatewayError] = None
            primary_attempted = models[0]
            attempt_errors: List[str] = []
            wall_deadline_mono = (
                time.monotonic() + max(route.timeoutSec * 2.0, 12.0)
                if options.priority == TaskPriority.USER_FACING or options.enforceWallClockDeadline
                else None
            )
            async with sem:
                wall_budget_exhausted = False
                for idx, model in enumerate(models):
                    now_loop = time.monotonic()
                    if wall_deadline_mono is not None and (wall_deadline_mono - now_loop) < 1.5:
                        last_err = last_err or GatewayError(
                            GatewayErrorKind.TIMEOUT,
                            f"Embedding wall-clock budget exhausted for task '{options.task}'.",
                            retryable=False,
                            provider=provider_id,
                        )
                        attempt_errors.append(f"{model}:WALL_TIMEOUT")
                        break
                    if now_loop < self._project_quota_open_until:
                        wait_left = max(1.0, round(self._project_quota_open_until - now_loop, 1))
                        last_err = GatewayError(
                            GatewayErrorKind.QUOTA_EXHAUSTED,
                            f"Shared provider quota cooldown active ({wait_left}s remaining).",
                            status_code=429,
                            retryable=False,
                            retry_after_sec=wait_left,
                            provider=provider_id,
                        )
                        attempt_errors.append(f"{model}:PROJECT_QUOTA_COOLDOWN")
                        break
                    if self._is_circuit_open(model):
                        last_err = GatewayError(
                            GatewayErrorKind.CIRCUIT_OPEN,
                            f"Circuit breaker open for model '{model}'.",
                            model=model,
                            provider=provider_id,
                        )
                        attempt_errors.append(f"{model}:CIRCUIT_OPEN")
                        continue

                    attempts = 1 + max(0, policy.maxRetriesPerModel)
                    for attempt in range(attempts):
                        call_timeout = route.timeoutSec
                        if wall_deadline_mono is not None:
                            rem = wall_deadline_mono - time.monotonic()
                            if rem < 1.5:
                                wall_budget_exhausted = True
                                last_err = last_err or GatewayError(
                                    GatewayErrorKind.TIMEOUT,
                                    f"Embedding wall-clock budget exhausted for task '{options.task}'.",
                                    retryable=False,
                                    model=model,
                                    provider=provider_id,
                                )
                                attempt_errors.append(f"{model}:WALL_TIMEOUT")
                                break
                            call_timeout = min(route.timeoutSec, max(1.5, rem))
                        if not await asyncio.to_thread(
                            self.admit_attempt, model, options.task,
                            background=options.priority > TaskPriority.USER_FACING,
                        ):
                            last_err = GatewayError(
                                GatewayErrorKind.RATE_LIMITED, "Background capacity reserved for interactive requests.",
                                status_code=429, model=model,
                            )
                            break
                        started = time.monotonic()
                        try:
                            raw = await adapter.embed_content(
                                model=model,
                                payload=req_payload,
                                timeout_sec=call_timeout,
                            )
                            latency_ms = int((time.monotonic() - started) * 1000)
                            emb = raw.get("embedding") if isinstance(raw.get("embedding"), dict) else {}
                            raw_vals = emb.get("values") if isinstance(emb, dict) else None
                            if not isinstance(raw_vals, list) or not raw_vals:
                                schema_err = GatewayError(
                                    GatewayErrorKind.SCHEMA_MISMATCH,
                                    f"Embedding model '{model}' returned empty vector.",
                                    retryable=False,
                                    model=model,
                                    provider=provider_id,
                                )
                                self._record_failure(model, schema_err, policy, task=options.task)
                                last_err = schema_err
                                attempt_errors.append(f"{model}:SCHEMA_MISMATCH")
                                break

                            values = [round(float(v), 6) for v in raw_vals]
                            in_tok = max(1, len(clean_text[:4000]) // 4)
                            if idx > 0:
                                with self._lock:
                                    self._fallback_counts[options.task] = self._fallback_counts.get(options.task, 0) + 1
                            cost = self._record_success(
                                task=options.task,
                                model=model,
                                latency_ms=latency_ms,
                                input_tokens=in_tok,
                                output_tokens=0,
                                cached_tokens=0,
                            )
                            result = GatewayResult(
                                provider=provider_id,
                                model=model,
                                task=options.task,
                                primaryModelAttempted=primary_attempted,
                                fallbackUsed=idx > 0,
                                attemptErrors=attempt_errors,
                                cached=False,
                                latencyMs=latency_ms,
                                inputTokens=in_tok,
                                outputTokens=0,
                                cachedTokens=0,
                                estimatedCostUsd=cost,
                                embeddingValues=values,
                            )
                            self._cache_put(options.cacheKey, options.cacheTtlSec, result)
                            return result
                        except asyncio.CancelledError:
                            raise
                        except GatewayError as exc:
                            self._record_failure(model, exc, policy, task=options.task)
                            last_err = exc
                            attempt_errors.append(f"{model}:{exc.kind.value}")
                            if self._is_model_fallback_invalid_request(exc):
                                break
                            if exc.kind in (
                                GatewayErrorKind.INVALID_REQUEST,
                                GatewayErrorKind.AUTH_FAILED,
                                GatewayErrorKind.SAFETY_BLOCKED,
                                GatewayErrorKind.NOT_CONFIGURED,
                            ):
                                raise exc
                            if exc.kind == GatewayErrorKind.QUOTA_EXHAUSTED:
                                break
                            if exc.retryable and attempt + 1 < attempts:
                                base_delay = exc.retry_after_sec or (0.35 * (2**attempt))
                                sleep_sec = min(3.5, base_delay + random.uniform(0.05, 0.2))
                                if wall_deadline_mono is not None and (wall_deadline_mono - time.monotonic()) <= sleep_sec + 1.5:
                                    wall_budget_exhausted = True
                                    break
                                await asyncio.sleep(sleep_sec)
                                continue
                            break
                    if wall_budget_exhausted:
                        break

            if last_err is not None:
                raise last_err
            raise GatewayError(GatewayErrorKind.UNKNOWN, "All embedding attempts failed.")

        return await self._run_with_singleflight(options.idempotencyKey or options.cacheKey, _execute)

    def record_external_call(
        self,
        *,
        task: str,
        model: str,
        latency_ms: int,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_tokens: int = 0,
        error_kind: Optional[GatewayErrorKind] = None,
        retry_after_sec: Optional[float] = None,
    ) -> None:
        """Allows streaming endpoints (e.g., SSE chat) to record gateway metrics and accounting."""
        if error_kind is None:
            self._record_success(
                task=task,
                model=model,
                latency_ms=latency_ms,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_tokens=cached_tokens,
            )
        else:
            policy = self.get_policy()
            self._record_failure(
                model,
                GatewayError(error_kind, error_kind.value, model=model, retry_after_sec=retry_after_sec),
                policy,
                task=task,
            )

    def get_metrics_snapshot(self) -> Dict[str, Any]:
        policy = self.get_policy()
        now = time.monotonic()
        disabled_set = set(policy.disabledModels or [])
        try:
            model_usage_today = self.usage.summary()
        except sqlite3.Error:
            model_usage_today = {}
        with self._lock:
            self._roll_periods_if_needed_locked()
            expired_keys = [k for k, (exp, _val) in self._cache.items() if now >= exp]
            for ek in expired_keys:
                self._cache.pop(ek, None)
            total_cache = self._cache_hits + self._cache_misses
            hit_rate = round((self._cache_hits / total_cache), 4) if total_cache > 0 else 0.0
            open_circuits = {
                m: round(until - now, 1)
                for m, until in self._model_open_until.items()
                if until > now and m not in disabled_set
            }
            models_summary: Dict[str, Dict[str, Any]] = {}
            for m, s in self._model_stats.items():
                reqs = max(1, s["requests"])
                models_summary[m] = {
                    **s,
                    "avgLatencyMs": int(round(s["totalLatencyMs"] / reqs)) if s["requests"] > 0 else 0,
                    "circuitOpen": m in open_circuits,
                    "circuitRetryAfterSec": open_circuits.get(m, 0.0),
                    "disabled": m in (policy.disabledModels or []),
                }

            effective_routes: Dict[str, Dict[str, Any]] = {}
            for tname in DEFAULT_TASK_ROUTES.keys():
                r = self._resolve_route(tname, policy)  # type: ignore[arg-type]
                effective_routes[tname] = r.model_dump(mode="json")

            return {
                "providerConfigured": self._adapters["google_gemini"].is_configured(),
                "telemetryScope": "worker_process",
                "modelUsageToday": model_usage_today,
                "costIsEstimated": True,
                "globalPaused": policy.globalPaused,
                "pausedReason": policy.pausedReason,
                "disabledModels": list(policy.disabledModels or []),
                "projectQuotaCooldownSec": max(0.0, round(self._project_quota_open_until - now, 1)),
                "dayKey": self._day_key,
                "monthKey": self._month_key,
                "dailyRequests": self._daily_requests,
                "dailyTokens": self._daily_tokens,
                "dailyTokenBudget": policy.dailyTokenBudget,
                "dailyBudgetUtilization": (
                    round(self._daily_tokens / policy.dailyTokenBudget, 4)
                    if policy.dailyTokenBudget > 0
                    else 0.0
                ),
                "dailyCostUsd": self._daily_cost_usd,
                "monthlyTokens": self._monthly_tokens,
                "monthlyCostUsd": self._monthly_cost_usd,
                "monthlyCostBudgetUsd": policy.monthlyCostBudgetUsd,
                "cacheHits": self._cache_hits,
                "cacheMisses": self._cache_misses,
                "cacheHitRate": hit_rate,
                "cacheEntries": len(self._cache),
                "openCircuits": open_circuits,
                "errorCounts": dict(self._error_counts),
                "taskCounts": dict(self._task_counts),
                "taskErrorCounts": dict(self._task_error_counts),
                "taskCostsUsd": dict(self._task_costs),
                "fallbackCounts": dict(self._fallback_counts),
                "models": models_summary,
                "taskRoutes": effective_routes,
                "decision1Thresholds": {
                    "fitConfidenceMin": policy.decision1FitConfidenceMin,
                    "classificationConfidenceMin": policy.decision1ClassificationConfidenceMin,
                },
                "eiV3Policy": {
                    "eiV3Enabled": policy.eiV3Enabled,
                    "userUnderstandingRefreshIntervalSec": policy.userUnderstandingRefreshIntervalSec,
                    "userUnderstandingMinSignalsForRefresh": policy.userUnderstandingMinSignalsForRefresh,
                    "homepageCompositionTtlSec": policy.homepageCompositionTtlSec,
                    "homepageCompositionStaleMaxSec": policy.homepageCompositionStaleMaxSec,
                    "catalogIndexingEnabled": policy.catalogIndexingEnabled,
                    "semanticRetrievalEnabled": policy.semanticRetrievalEnabled,
                    "embeddingDimensionality": policy.embeddingDimensionality,
                    "maxComposeRefreshesPerUserPerHour": policy.maxComposeRefreshesPerUserPerHour,
                    "refreshLeaseTtlSec": policy.refreshLeaseTtlSec,
                    "refreshMaxConcurrency": policy.refreshMaxConcurrency,
                    "catalogSweepPagesPerInvocation": policy.catalogSweepPagesPerInvocation,
                    "catalogRefreshIntervalSec": policy.catalogRefreshIntervalSec,
                    "metadataFreshnessTtlSec": policy.metadataFreshnessTtlSec,
                    "hydrationMaxItemsPerInvocation": policy.hydrationMaxItemsPerInvocation,
                    "hydrationCooldownSec": policy.hydrationCooldownSec,
                    "geminiCatalogEnrichmentEnabled": policy.geminiCatalogEnrichmentEnabled,
                    "catalogEnrichmentMaxPerInvocation": policy.catalogEnrichmentMaxPerInvocation,
                    "catalogEnrichmentMinPopularity": policy.catalogEnrichmentMinPopularity,
                    "catalogEnrichmentRefreshSec": policy.catalogEnrichmentRefreshSec,
                    "catalogWebSearchGroundingEnabled": policy.catalogWebSearchGroundingEnabled,
                    "embeddingMaxPerInvocation": policy.embeddingMaxPerInvocation,
                    "streamVerificationEnabled": policy.streamVerificationEnabled,
                    "streamVerificationTtlSec": policy.streamVerificationTtlSec,
                    "streamVerificationMaxChecksPerCompose": policy.streamVerificationMaxChecksPerCompose,
                    "streamVerificationCronBudget": policy.streamVerificationCronBudget,
                    "allowUnknownStreamStatusInRecommendations": policy.allowUnknownStreamStatusInRecommendations,
                    "catalogProviders": policy.catalogProviders,
                },
            }


_POLICY_MEMO_LOCK = threading.Lock()
_POLICY_MEMO: Optional[Tuple[Any, GatewayRuntimeConfig]] = None


def _load_policy_from_remote_config() -> GatewayRuntimeConfig:
    global _POLICY_MEMO
    try:
        from config import service as config_service

        published = config_service.get_published_policy_cached()
        raw_intel = getattr(published.config, "intelligence", None)
        if raw_intel is not None:
            memo = _POLICY_MEMO
            if memo is not None and memo[0] is raw_intel:
                return memo[1]
            validated = GatewayRuntimeConfig.model_validate(raw_intel.model_dump(mode="json"))
            with _POLICY_MEMO_LOCK:
                _POLICY_MEMO = (raw_intel, validated)
            return validated
    except Exception:
        pass
    return GatewayRuntimeConfig()


_gateway_lock = threading.Lock()
_gateway_singleton: Optional[ModelGateway] = None


def get_model_gateway() -> ModelGateway:
    global _gateway_singleton
    with _gateway_lock:
        if _gateway_singleton is None:
            _gateway_singleton = ModelGateway(usage=UsageLedger.deployed())
        return _gateway_singleton


def reset_model_gateway_for_testing(gateway: Optional[ModelGateway] = None) -> ModelGateway:
    global _gateway_singleton
    with _gateway_lock:
        _gateway_singleton = gateway or ModelGateway()
        return _gateway_singleton
