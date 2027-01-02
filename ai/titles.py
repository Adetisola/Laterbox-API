"""Contextual conversation title generation with Gemini + deterministic local fallback."""

from __future__ import annotations

import logging
import os
import re
from typing import Optional, Tuple

from ai.voice_policy import sanitize_title_text

logger = logging.getLogger("laterbox_ai.titles")


def _get_httpx():
    mod = globals().get("httpx")
    if mod is None:
        import httpx as _httpx
        globals()["httpx"] = _httpx
        return _httpx
    return mod


def __getattr__(name: str):
    if name == "httpx":
        return _get_httpx()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

DEFAULT_GEMINI_TITLE_MODEL = "gemini-flash-lite-latest"
GEMINI_GENERATE_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

_LEADING_FILLER_RE = re.compile(
    r"^(?:hey\s+laterbox[,!\s]*|hi\s+laterbox[,!\s]*|hello[,!\s]*|please\s+|can\s+you\s+(?:please\s+)?|could\s+you\s+(?:please\s+)?|would\s+you\s+(?:please\s+)?|i\s+want\s+to\s+|i\s+need\s+to\s+|help\s+me\s+|tell\s+me\s+|show\s+me\s+|find\s+me\s+)",
    re.IGNORECASE,
)


def get_gemini_api_key() -> Optional[str]:
    val = os.environ.get("GEMINI_API_KEY", "").strip()
    return val or None


def get_gemini_title_model() -> str:
    val = os.environ.get("GEMINI_TITLE_MODEL", "").strip()
    return val or DEFAULT_GEMINI_TITLE_MODEL


def extractive_fallback_title(first_user_message: str) -> str:
    """Create a concise readable title locally without network calls."""
    cleaned = re.sub(r"\s+", " ", (first_user_message or "").strip())
    if not cleaned:
        return "Laterbox chat"

    stripped = _LEADING_FILLER_RE.sub("", cleaned).strip()
    candidate = stripped if len(stripped) >= 4 else cleaned
    candidate = candidate.rstrip("?.!,:;")

    words = candidate.split()
    if len(words) > 7:
        candidate = " ".join(words[:7])

    if len(candidate) > 44:
        cut = candidate[:44].rsplit(" ", 1)[0].strip()
        candidate = cut if len(cut) >= 8 else candidate[:44].strip()

    if not candidate:
        return "Laterbox chat"

    candidate = candidate[0].upper() + candidate[1:]
    return sanitize_title_text(candidate) or "Laterbox chat"


def generate_conversation_title(
    *,
    first_user_message: str,
    first_assistant_reply: Optional[str] = None,
    current_title: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Generate a concise contextual conversation title (3-6 words).
    Returns (title, source) where source is 'gemini' or 'fallback'.
    """
    clean_prompt = (first_user_message or "").strip()
    if not clean_prompt:
        return "Laterbox chat", "fallback"

    api_key = get_gemini_api_key()
    model = get_gemini_title_model()
    if api_key:
        try:
            from gateway import GatewayRequestOptions, TaskPriority, get_model_gateway
            gateway = get_model_gateway()
            policy = gateway.get_policy()
            gateway._check_gate_and_budget(
                GatewayRequestOptions(task="title_generation", priority=TaskPriority.CATALOGUE_BACKGROUND),
                policy,
            )
            if (policy.globalPaused or model in set(policy.disabledModels or [])
                    or gateway._is_circuit_open(model)
                    or not gateway.admit_attempt(model, "title_generation", background=True)):
                api_key = None
        except Exception:
            api_key = None
    if api_key:
        url = f"{GEMINI_GENERATE_BASE}/{model}:generateContent"
        reply_excerpt = (first_assistant_reply or "").strip()[:300]
        instruction = (
            "Write a short, descriptive conversation title (3 to 6 words, sentence case, no quotes, no trailing period). "
            "Do not use vague titles like 'New conversation' or 'Chat'."
        )
        context_text = f"User prompt: {clean_prompt[:400]}"
        if reply_excerpt:
            context_text += f"\nAssistant response excerpt: {reply_excerpt}"

        payload = {
            "system_instruction": {"parts": [{"text": instruction}]},
            "contents": [{"role": "user", "parts": [{"text": context_text}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 32},
        }
        import time as _time

        t_attempt = _time.monotonic()
        try:
            with _get_httpx().Client(timeout=5.0) as client:
                resp = client.post(
                    url,
                    headers={
                        "Content-Type": "application/json",
                        "x-goog-api-key": api_key,
                    },
                    json=payload,
                )
            if resp.is_success:
                data = resp.json()
                try:
                    from gateway import get_model_gateway
                    u_meta = data.get("usageMetadata") if isinstance(data, dict) else None
                    in_tok = int((u_meta or {}).get("promptTokenCount") or 0)
                    out_tok = int((u_meta or {}).get("candidatesTokenCount") or 0)
                    get_model_gateway().record_external_call(
                        task="title_generation",
                        model=model,
                        latency_ms=int((_time.monotonic() - t_attempt) * 1000),
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                    )
                except Exception:
                    pass
                candidates = data.get("candidates") or []
                if candidates:
                    parts = (candidates[0].get("content") or {}).get("parts") or []
                    raw_text = "".join(
                        p.get("text", "") for p in parts if isinstance(p, dict)
                    )
                    sanitized = sanitize_title_text(raw_text)
                    if sanitized:
                        return sanitized, "gemini"
            else:
                try:
                    from gateway import get_model_gateway
                    from gateway.adapters import classify_http_error, parse_retry_after_header

                    classified = classify_http_error(
                        resp.status_code,
                        resp.text,
                        model=model,
                        retry_after_sec=parse_retry_after_header(resp.headers.get("retry-after")),
                        secret_to_redact=api_key,
                    )
                    get_model_gateway().record_external_call(
                        task="title_generation",
                        model=model,
                        latency_ms=int((_time.monotonic() - t_attempt) * 1000),
                        error_kind=classified.kind,
                        retry_after_sec=classified.retry_after_sec,
                    )
                except Exception:
                    pass
        except Exception as exc:
            try:
                from gateway import GatewayErrorKind, get_model_gateway
                get_model_gateway().record_external_call(
                    task="title_generation",
                    model=model,
                    latency_ms=int((_time.monotonic() - t_attempt) * 1000),
                    error_kind=GatewayErrorKind.CONNECTION_ERROR,
                )
            except Exception:
                pass
            logger.debug("Gemini title generation fell back locally: %s", exc)

    fallback = extractive_fallback_title(clean_prompt)
    _ = current_title
    return fallback, "fallback"
