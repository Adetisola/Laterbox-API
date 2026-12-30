"""Provider-independent adapters for the Laterbox Model Gateway."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, Optional, Protocol

from gateway.models import GatewayError, GatewayErrorKind

GEMINI_MODELS_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"

_AI_KEY_RE = re.compile(r"AIza[0-9A-Za-z_-]{16,}")
_AI_ALT_KEY_RE = re.compile(r"AQ\.[0-9A-Za-z_-]{16,}")
_BEARER_RE = re.compile(r"Bearer\s+[A-Za-z0-9._-]{16,}", re.IGNORECASE)


def get_gemini_api_key() -> Optional[str]:
    val = os.environ.get("GEMINI_API_KEY", "").strip()
    return val or None


def redact_secrets(text: str, explicit_secret: Optional[str] = None) -> str:
    clean = str(text or "")
    if explicit_secret and len(explicit_secret) >= 8:
        clean = clean.replace(explicit_secret, "[REDACTED]")
    clean = _AI_KEY_RE.sub("[REDACTED_KEY]", clean)
    clean = _AI_ALT_KEY_RE.sub("[REDACTED_KEY]", clean)
    clean = _BEARER_RE.sub("Bearer [REDACTED]", clean)
    return clean


def _get_httpx():
    import httpx
    return httpx


def parse_retry_after_header(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        secs = float(raw)
        return max(0.2, min(120.0, secs))
    except ValueError:
        return None


def classify_http_error(
    status_code: int,
    raw_body: str,
    *,
    model: str,
    provider: str = "google_gemini",
    retry_after_sec: Optional[float] = None,
    secret_to_redact: Optional[str] = None,
) -> GatewayError:
    redacted_body = redact_secrets(raw_body, secret_to_redact)
    snippet = redacted_body[:240]
    lower = redacted_body[:4096].lower()
    if status_code == 429:
        is_transient_rate_limit = any(
            tok in lower
            for tok in ("per_minute", "per minute", "perminute", "per_second", "per second", "persecond")
        )
        is_daily_or_project = (not is_transient_rate_limit) and any(
            tok in lower
            for tok in (
                "per_day",
                "perday",
                "per day",
                "quota exceeded for metric",
                "daily limit",
                "exceeded your current quota",
                "plan and billing",
                "free_tier",
            )
        )
        kind = GatewayErrorKind.QUOTA_EXHAUSTED if is_daily_or_project else GatewayErrorKind.RATE_LIMITED
        return GatewayError(
            kind,
            f"Upstream rate limit/quota hit ({status_code}).",
            status_code=429,
            retryable=(kind == GatewayErrorKind.RATE_LIMITED),
            retry_after_sec=retry_after_sec,
            model=model,
            provider=provider,
        )
    if status_code in (401, 403):
        return GatewayError(
            GatewayErrorKind.AUTH_FAILED,
            f"Upstream authentication/permission error ({status_code}).",
            status_code=status_code,
            retryable=False,
            model=model,
            provider=provider,
        )
    if status_code in (400, 404, 422):
        if any(tok in lower for tok in ("safety", "prohibited_content", "content_blocked", "blocklist")):
            return GatewayError(
                GatewayErrorKind.SAFETY_BLOCKED,
                f"Upstream safety filter rejected input ({status_code}).",
                status_code=status_code,
                retryable=False,
                model=model,
                provider=provider,
            )
        return GatewayError(
            GatewayErrorKind.INVALID_REQUEST,
            f"Upstream rejected invalid request ({status_code}): {snippet}",
            status_code=status_code,
            retryable=False,
            model=model,
            provider=provider,
        )
    if status_code >= 500:
        return GatewayError(
            GatewayErrorKind.SERVER_ERROR,
            f"Upstream server error ({status_code}).",
            status_code=status_code,
            retryable=True,
            retry_after_sec=retry_after_sec,
            model=model,
            provider=provider,
        )
    return GatewayError(
        GatewayErrorKind.UNKNOWN,
        f"Unexpected HTTP {status_code}: {snippet}",
        status_code=status_code,
        retryable=False,
        model=model,
        provider=provider,
    )


class ProviderAdapter(Protocol):
    provider_id: str

    def is_configured(self) -> bool: ...

    async def generate_content(
        self,
        *,
        model: str,
        payload: Dict[str, Any],
        timeout_sec: float,
    ) -> Dict[str, Any]: ...

    async def decide(
        self,
        *,
        model: str,
        payload: Dict[str, Any],
        timeout_sec: float,
    ) -> Dict[str, Any]: ...

    async def embed_content(
        self,
        *,
        model: str,
        payload: Dict[str, Any],
        timeout_sec: float,
    ) -> Dict[str, Any]: ...


class GeminiRestAdapter:
    """Google Gemini REST adapter for GenerateContent, EmbedContent, and Decisions v1beta APIs."""

    provider_id = "google_gemini"

    def is_configured(self) -> bool:
        return bool(get_gemini_api_key())

    def _require_key(self) -> str:
        key = get_gemini_api_key()
        if not key:
            raise GatewayError(
                GatewayErrorKind.NOT_CONFIGURED,
                "Model provider credentials are not configured.",
                retryable=False,
                provider=self.provider_id,
            )
        return key

    def _get_async_client(self, timeout_sec: float):
        import asyncio

        hx = _get_httpx()
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
        clients = getattr(self, "_async_clients_by_loop", None)
        if clients is None:
            clients = {}
            self._async_clients_by_loop = clients
        cached = clients.get(loop_id)
        if cached is not None:
            cached_loop, cached_client = cached
            if cached_loop is loop and not loop.is_closed() and not getattr(cached_client, "is_closed", False):
                return cached_client
        # Prune closed loops
        for old_id in [k for k, (lp, _cl) in list(clients.items()) if lp.is_closed() or getattr(_cl, "is_closed", False)]:
            clients.pop(old_id, None)
        client = hx.AsyncClient(
            timeout=hx.Timeout(connect=10.0, read=max(30.0, timeout_sec), write=15.0, pool=10.0),
            limits=hx.Limits(max_connections=50, max_keepalive_connections=20, keepalive_expiry=90.0),
        )
        clients[loop_id] = (loop, client)
        return client

    async def generate_content(
        self,
        *,
        model: str,
        payload: Dict[str, Any],
        timeout_sec: float,
    ) -> Dict[str, Any]:
        api_key = self._require_key()
        hx = _get_httpx()
        url = f"{GEMINI_MODELS_BASE}/{model}:generateContent"
        try:
            client = self._get_async_client(timeout_sec)
            resp = await client.post(
                url,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                json=payload,
                timeout=timeout_sec,
            )
        except hx.TimeoutException as exc:
            raise GatewayError(
                GatewayErrorKind.TIMEOUT,
                f"Upstream model timed out after {timeout_sec}s.",
                retryable=True,
                model=model,
                provider=self.provider_id,
            ) from exc
        except hx.HTTPError as exc:
            raise GatewayError(
                GatewayErrorKind.CONNECTION_ERROR,
                f"Upstream connection failed: {type(exc).__name__}",
                retryable=True,
                model=model,
                provider=self.provider_id,
            ) from exc

        if not resp.is_success:
            raise classify_http_error(
                resp.status_code,
                resp.text,
                model=model,
                provider=self.provider_id,
                retry_after_sec=parse_retry_after_header(resp.headers.get("Retry-After")),
                secret_to_redact=api_key,
            )

        try:
            return resp.json()
        except Exception as exc:
            raise GatewayError(
                GatewayErrorKind.SCHEMA_MISMATCH,
                "Upstream returned malformed JSON response.",
                retryable=False,
                model=model,
                provider=self.provider_id,
            ) from exc

    async def embed_content(
        self,
        *,
        model: str,
        payload: Dict[str, Any],
        timeout_sec: float,
    ) -> Dict[str, Any]:
        api_key = self._require_key()
        hx = _get_httpx()
        url = f"{GEMINI_MODELS_BASE}/{model}:embedContent"
        try:
            client = self._get_async_client(timeout_sec)
            resp = await client.post(
                url,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                json=payload,
                timeout=timeout_sec,
            )
        except hx.TimeoutException as exc:
            raise GatewayError(
                GatewayErrorKind.TIMEOUT,
                f"Embedding model timed out after {timeout_sec}s.",
                retryable=True,
                model=model,
                provider=self.provider_id,
            ) from exc
        except hx.HTTPError as exc:
            raise GatewayError(
                GatewayErrorKind.CONNECTION_ERROR,
                f"Embedding connection failed: {type(exc).__name__}",
                retryable=True,
                model=model,
                provider=self.provider_id,
            ) from exc

        if not resp.is_success:
            raise classify_http_error(
                resp.status_code,
                resp.text,
                model=model,
                provider=self.provider_id,
                retry_after_sec=parse_retry_after_header(resp.headers.get("Retry-After")),
                secret_to_redact=api_key,
            )

        try:
            return resp.json()
        except Exception as exc:
            raise GatewayError(
                GatewayErrorKind.SCHEMA_MISMATCH,
                "Embedding API returned malformed JSON response.",
                retryable=False,
                model=model,
                provider=self.provider_id,
            ) from exc

    async def decide(
        self,
        *,
        model: str,
        payload: Dict[str, Any],
        timeout_sec: float,
    ) -> Dict[str, Any]:
        api_key = self._require_key()
        hx = _get_httpx()
        body = {"model": model, **payload}
        try:
            client = self._get_async_client(timeout_sec)
            resp = await client.post(
                GEMINI_DECISIONS_URL,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                json=body,
                timeout=timeout_sec,
            )
        except hx.TimeoutException as exc:
            raise GatewayError(
                GatewayErrorKind.TIMEOUT,
                f"Decisions API timed out after {timeout_sec}s.",
                retryable=True,
                model=model,
                provider=self.provider_id,
            ) from exc
        except hx.HTTPError as exc:
            raise GatewayError(
                GatewayErrorKind.CONNECTION_ERROR,
                f"Decisions API connection failed: {type(exc).__name__}",
                retryable=True,
                model=model,
                provider=self.provider_id,
            ) from exc

        if not resp.is_success:
            raise classify_http_error(
                resp.status_code,
                resp.text,
                model=model,
                provider=self.provider_id,
                retry_after_sec=parse_retry_after_header(resp.headers.get("Retry-After")),
                secret_to_redact=api_key,
            )

        try:
            return resp.json()
        except Exception as exc:
            raise GatewayError(
                GatewayErrorKind.SCHEMA_MISMATCH,
                "Decisions API returned malformed JSON payload.",
                retryable=False,
                model=model,
                provider=self.provider_id,
            ) from exc
