"""Gemini Text-to-Speech endpoint with minimal contextual tags and in-memory LRU cache."""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
import hashlib
import io
import logging
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import wave

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

import security
from ai import titles

logger = logging.getLogger("laterbox_ai.tts")

router = APIRouter(tags=["ai"])

DEFAULT_GEMINI_TTS_MODEL = "gemini-3.8-flash-lite-tts"
FALLBACK_GEMINI_TTS_MODELS = (
    "gemini-3.8-flash-lite-tts",
    "gemini-3.1-flash-tts-preview",
    "gemini-3.8-flash-tts",
)
GEMINI_GENERATE_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
TTS_CACHE_MAX_ENTRIES = 50
TTS_REQUEST_TIMEOUT_SEC = 22.0


def _tts_cache_ttl_sec() -> float:
    raw = (os.environ.get("LATERBOX_TTS_CACHE_TTL_SEC") or "3600").strip()
    try:
        return max(1.0, float(raw))
    except ValueError:
        return 3600.0


_EXISTING_TAG_RE = re.compile(
    r"<\s*(?:sigh|chuckle|laugh|gasp|groan|yawn|cough|clear_throat)\s*>",
    re.IGNORECASE,
)
_SELF_CORRECTION_CLAUSE_RE = re.compile(
    r"(?:^|(?<=[.!?]\s)|(?<=,\s)|(?<=;\s)|(?<=—\s)|(?<=-\s))"
    r"(?=(?:sorry\b|my mistake\b|i apologize\b|i misspoke\b|actually,))",
    re.IGNORECASE,
)
_LIGHT_PARENTHETICAL_RE = re.compile(
    r"\(([^()\n]{4,60})\)",
)
_LIGHT_ASIDE_SKIP_RE = re.compile(
    r"https?://|\b\d{4}\b|^\d+(?:[.,:/-]\d+)*$|[{}[\]=]",
    re.IGNORECASE,
)
_PCM_RATE_RE = re.compile(r"rate=(\d+)", re.IGNORECASE)
_PCM_CHANNELS_RE = re.compile(r"channels=(\d+)", re.IGNORECASE)

_tts_cache_lock = threading.Lock()
_tts_cache: "OrderedDict[str, Tuple[float, Dict[str, Any]]]" = OrderedDict()
_tts_http_client_lock = threading.Lock()
_tts_http_client: Any = None
_TTS_CACHE_MAX_BYTES = 32 * 1024 * 1024


def _get_pooled_tts_client(timeout_sec: float):
    global _tts_http_client
    hx = _get_httpx()
    if getattr(hx, "__name__", "") != "httpx":
        return None
    client = _tts_http_client
    if client is not None and not getattr(client, "is_closed", False):
        return client
    with _tts_http_client_lock:
        client = _tts_http_client
        if client is None or getattr(client, "is_closed", False):
            client = hx.Client(
                timeout=hx.Timeout(connect=8.0, read=timeout_sec, write=15.0, pool=8.0),
                limits=hx.Limits(max_connections=20, max_keepalive_connections=10, keepalive_expiry=90.0),
            )
            _tts_http_client = client
        return client


def _tts_encode_wav_result(raw_bytes: bytes, raw_mime: str, tagged_text: str, speed: float) -> Dict[str, Any]:
    wav_bytes, out_mime, duration_ms = _normalize_to_wav(raw_bytes, raw_mime, tagged_text, speed)
    return {
        "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
        "mime_type": out_mime,
        "duration_estimate_ms": duration_ms,
    }


def _run_tts_attempts_with_client(
    client: Any,
    candidates: List[str],
    api_key: str,
    payload: Dict[str, Any],
    per_attempt_timeout: float,
) -> Optional[Tuple[bytes, str]]:
    from gateway import get_model_gateway
    gateway = get_model_gateway()
    for idx, tts_model in enumerate(candidates):
        if gateway._is_circuit_open(tts_model):
            continue
        gateway.admit_attempt(tts_model, "assistant_tts", background=False)
        if idx > 0:
            time.sleep(min(0.3 * (2 ** (idx - 1)), 0.8))
        url = f"{GEMINI_GENERATE_BASE}/{tts_model}:generateContent"
        t_attempt = time.monotonic()
        try:
            resp = client.post(
                url,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                json=payload,
                timeout=per_attempt_timeout,
            )
        except Exception as exc:
            try:
                from gateway import GatewayErrorKind, get_model_gateway
                get_model_gateway().record_external_call(
                    task="assistant_tts",
                    model=tts_model,
                    latency_ms=int((time.monotonic() - t_attempt) * 1000),
                    error_kind=GatewayErrorKind.CONNECTION_ERROR,
                )
            except Exception:
                pass
            logger.warning(
                "Assistant TTS request failed (%s) for model=%s: %s",
                type(exc).__name__,
                tts_model,
                exc,
            )
            continue

        if not resp.is_success:
            try:
                from gateway import get_model_gateway
                from gateway.adapters import classify_http_error, parse_retry_after_header

                classified = classify_http_error(
                    resp.status_code,
                    resp.text,
                    model=tts_model,
                    retry_after_sec=parse_retry_after_header(resp.headers.get("retry-after")),
                    secret_to_redact=api_key,
                )
                get_model_gateway().record_external_call(
                    task="assistant_tts",
                    model=tts_model,
                    latency_ms=int((time.monotonic() - t_attempt) * 1000),
                    error_kind=classified.kind,
                    retry_after_sec=classified.retry_after_sec,
                )
            except Exception:
                pass
            logger.warning(
                "Assistant TTS upstream HTTP %s for model=%s",
                resp.status_code,
                tts_model,
            )
            if resp.status_code in (400, 401, 403):
                break
            continue

        try:
            data = resp.json()
        except Exception as exc:
            logger.warning("Assistant TTS invalid JSON response for model=%s: %s", tts_model, exc)
            continue

        candidate_audio = _extract_audio_from_gemini_payload(data)
        if candidate_audio is None:
            logger.warning("Assistant TTS response contained no audio inlineData for model=%s", tts_model)
            continue
        try:
            from gateway import get_model_gateway
            u_meta = data.get("usageMetadata") if isinstance(data, dict) else None
            in_tok = int((u_meta or {}).get("promptTokenCount") or 0)
            out_tok = int((u_meta or {}).get("candidatesTokenCount") or 0)
            get_model_gateway().record_external_call(
                task="assistant_tts",
                model=tts_model,
                latency_ms=int((time.monotonic() - t_attempt) * 1000),
                input_tokens=in_tok,
                output_tokens=out_tok,
            )
        except Exception:
            pass
        return candidate_audio
    return None


_tts_rate_lock = threading.Lock()
_tts_rate_timestamps: "OrderedDict[str, List[float]]" = OrderedDict()
_TTS_RATE_LIMIT_PER_HOUR = 60


class AssistantTtsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=4000)
    voice: str = Field(default="Aoede", min_length=1, max_length=40, pattern=r"^[A-Za-z0-9_-]+$")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


def _allow_tts_request(key: str, now_mono: float) -> bool:
    cutoff = now_mono - 3600.0
    with _tts_rate_lock:
        if len(_tts_rate_timestamps) > 5000:
            stale = [k for k, vals in _tts_rate_timestamps.items() if not vals or vals[-1] <= cutoff]
            for k in stale:
                _tts_rate_timestamps.pop(k, None)
            while len(_tts_rate_timestamps) > 5000:
                _tts_rate_timestamps.popitem(last=False)
        entries = [ts for ts in _tts_rate_timestamps.get(key, []) if ts > cutoff]
        if len(entries) >= _TTS_RATE_LIMIT_PER_HOUR:
            _tts_rate_timestamps[key] = entries
            _tts_rate_timestamps.move_to_end(key)
            return False
        entries.append(now_mono)
        _tts_rate_timestamps[key] = entries
        _tts_rate_timestamps.move_to_end(key)
        return True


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


def get_gemini_tts_model() -> str:
    val = os.environ.get("GEMINI_TTS_MODEL", "").strip()
    return val or DEFAULT_GEMINI_TTS_MODEL


def get_gemini_tts_model_candidates() -> List[str]:
    ordered: List[str] = []
    primary = get_gemini_tts_model()
    for candidate in (primary, *FALLBACK_GEMINI_TTS_MODELS):
        if candidate and candidate not in ordered:
            ordered.append(candidate)
    return ordered


def reset_tts_cache() -> None:
    with _tts_cache_lock:
        _tts_cache.clear()


def insert_contextual_expressive_tag(text: str) -> str:
    """
    Insert at most one subtle expressive tag when clearly warranted:
    - <sigh> before an apology / self-correction clause (e.g. sorry, my mistake, actually,)
    - <chuckle> at the end of a genuinely light parenthetical aside
    Leaves text untouched if already tagged or uncertain.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    if _EXISTING_TAG_RE.search(cleaned):
        return cleaned

    sigh_match = _SELF_CORRECTION_CLAUSE_RE.search(cleaned)
    if sigh_match:
        idx = sigh_match.start()
        return f"{cleaned[:idx]}<sigh> {cleaned[idx:]}"

    for paren_match in _LIGHT_PARENTHETICAL_RE.finditer(cleaned):
        inner = paren_match.group(1).strip()
        if not inner or _LIGHT_ASIDE_SKIP_RE.search(inner):
            continue
        if len(inner.split()) < 2:
            continue
        insert_pos = paren_match.end() - 1
        return f"{cleaned[:insert_pos]} <chuckle>{cleaned[insert_pos:]}"

    return cleaned


def _estimate_duration_ms(text: str, speed: float) -> int:
    word_count = max(1, len(re.findall(r"\S+", text)))
    safe_speed = max(0.5, min(2.0, float(speed or 1.0)))
    return max(350, int((word_count / (2.5 * safe_speed)) * 1000))


def _normalize_to_wav(raw_bytes: bytes, mime_type: str, text: str, speed: float) -> Tuple[bytes, str, int]:
    lower_mime = (mime_type or "").lower()
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate() or 24000
                dur_ms = max(1, int((frames / float(rate)) * 1000))
                return raw_bytes, "audio/wav", dur_ms
        except Exception:
            return raw_bytes, "audio/wav", _estimate_duration_ms(text, speed)

    if "l16" in lower_mime or "pcm" in lower_mime:
        rate_match = _PCM_RATE_RE.search(lower_mime)
        channels_match = _PCM_CHANNELS_RE.search(lower_mime)
        sample_rate = int(rate_match.group(1)) if rate_match else 24000
        channels = int(channels_match.group(1)) if channels_match else 1
        sample_width = 2  # 16-bit PCM
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(sample_width)
            wf.setframerate(sample_rate)
            wf.writeframes(raw_bytes)
        frame_bytes = max(1, channels * sample_width * sample_rate)
        dur_ms = max(1, int((len(raw_bytes) / float(frame_bytes)) * 1000))
        return buf.getvalue(), "audio/wav", dur_ms

    return raw_bytes, mime_type or "audio/wav", _estimate_duration_ms(text, speed)


def _extract_audio_from_gemini_payload(data: Dict[str, Any]) -> Optional[Tuple[bytes, str]]:
    candidates = data.get("candidates")
    if not isinstance(candidates, list):
        return None
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        content = cand.get("content")
        if not isinstance(content, dict):
            continue
        parts = content.get("parts")
        if not isinstance(parts, list):
            continue
        for part in parts:
            if not isinstance(part, dict):
                continue
            inline = part.get("inlineData") or part.get("inline_data")
            if not isinstance(inline, dict):
                continue
            b64_data = str(inline.get("data") or "").strip()
            if not b64_data:
                continue
            mime = str(inline.get("mimeType") or inline.get("mime_type") or "").strip()
            try:
                raw_bytes = base64.b64decode(b64_data, validate=False)
            except Exception:
                continue
            if raw_bytes:
                return raw_bytes, mime
    return None


def _cache_key(text: str, voice: str, speed: float, models: Tuple[str, ...] = ()) -> str:
    canonical = f"{text}\x00{voice}\x00{speed:.2f}\x00{','.join(models)}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@router.post("/api/assistant/tts", dependencies=[Depends(security.require_api_auth)])
async def post_assistant_tts(request: Request, body: AssistantTtsRequest):
    normalized_text = (body.text or "").strip()
    if not normalized_text:
        return JSONResponse(status_code=503, content={"error": "tts_unavailable"})

    disabled_models: set[str] = set()
    try:
        from gateway import get_model_gateway
    except ImportError:
        get_model_gateway = None  # type: ignore[assignment]
    if get_model_gateway is not None:
        try:
            gw = get_model_gateway()
            gw_policy = await asyncio.to_thread(gw.get_policy)
            if gw_policy.globalPaused:
                return JSONResponse(status_code=503, content={"error": "tts_unavailable"})
            disabled_models = set(gw_policy.disabledModels or [])
        except Exception as exc:
            logger.warning("TTS failed to load gateway policy; failing closed: %s", type(exc).__name__)
            return JSONResponse(status_code=503, content={"error": "tts_unavailable"})

    voice_name = (body.voice or "Aoede").strip() or "Aoede"
    speed = float(body.speed or 1.0)
    candidates = tuple(m for m in get_gemini_tts_model_candidates() if m not in disabled_models)
    if not candidates:
        return JSONResponse(status_code=503, content={"error": "tts_unavailable"})
    key = _cache_key(normalized_text, voice_name, speed, candidates)

    now_mono = time.monotonic()
    with _tts_cache_lock:
        cached = _tts_cache.get(key)
        if cached is not None:
            expires_at, cached_payload = cached
            if expires_at > now_mono:
                _tts_cache.move_to_end(key)
                return dict(cached_payload)
            _tts_cache.pop(key, None)

    identity = security.resolve_ei_identity(request)
    if not _allow_tts_request(identity.scope_key, now_mono):
        return JSONResponse(
            status_code=429,
            content={"error": "tts_rate_limited"},
            headers={"Retry-After": "60"},
        )

    api_key = titles.get_gemini_api_key()
    if not api_key:
        logger.warning("Assistant TTS unavailable: GEMINI_API_KEY not configured")
        return JSONResponse(status_code=503, content={"error": "tts_unavailable"})

    try:
        from gateway import GatewayError, GatewayRequestOptions, TaskPriority
        if get_model_gateway is None:
            return JSONResponse(status_code=503, content={"error": "tts_unavailable"})
        await asyncio.to_thread(
            gw._check_gate_and_budget,
            GatewayRequestOptions(task="assistant_tts", priority=TaskPriority.USER_FACING),
            gw_policy,
        )
    except GatewayError as exc:
        status_code = 429 if exc.status_code == 429 else 503
        return JSONResponse(status_code=status_code, content={"error": "tts_unavailable"})
    except Exception as exc:
        logger.warning("TTS gateway budget check failed; failing closed: %s", type(exc).__name__)
        return JSONResponse(status_code=503, content={"error": "tts_unavailable"})

    tagged_text = insert_contextual_expressive_tag(normalized_text)
    if speed >= 1.12:
        tts_prompt_text = f"Speak at a brisk, natural pace (~{speed:.2f}x): {tagged_text}"
    elif speed <= 0.88:
        tts_prompt_text = f"Speak at a calm, unhurried pace (~{speed:.2f}x): {tagged_text}"
    else:
        tts_prompt_text = tagged_text
    payload = {
        "contents": [{"role": "user", "parts": [{"text": tts_prompt_text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": voice_name,
                    }
                }
            },
        },
    }

    per_attempt_timeout = min(float(TTS_REQUEST_TIMEOUT_SEC), 18.0)

    def _run_tts_attempts() -> Optional[Tuple[bytes, str]]:
        pooled = _get_pooled_tts_client(per_attempt_timeout)
        if pooled is not None:
            return _run_tts_attempts_with_client(pooled, candidates, api_key, payload, per_attempt_timeout)
        with _get_httpx().Client(timeout=per_attempt_timeout) as client:
            return _run_tts_attempts_with_client(client, candidates, api_key, payload, per_attempt_timeout)

    extracted: Optional[Tuple[bytes, str]] = await asyncio.to_thread(_run_tts_attempts)

    if extracted is None:
        return JSONResponse(status_code=503, content={"error": "tts_unavailable"})

    raw_bytes, raw_mime = extracted
    if len(raw_bytes) > 65_536:
        result = await asyncio.to_thread(_tts_encode_wav_result, raw_bytes, raw_mime, tagged_text, speed)
    else:
        result = _tts_encode_wav_result(raw_bytes, raw_mime, tagged_text, speed)

    with _tts_cache_lock:
        _tts_cache[key] = (time.monotonic() + _tts_cache_ttl_sec(), dict(result))
        _tts_cache.move_to_end(key)
        total_bytes = sum(len(str(v[1].get("audio_base64") or "")) for v in _tts_cache.values())
        while len(_tts_cache) > TTS_CACHE_MAX_ENTRIES or (len(_tts_cache) > 1 and total_bytes > _TTS_CACHE_MAX_BYTES):
            _, (_, evicted) = _tts_cache.popitem(last=False)
            total_bytes -= len(str(evicted.get("audio_base64") or ""))

    return result
