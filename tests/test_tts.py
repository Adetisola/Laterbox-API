"""Tests for Gemini TTS endpoint POST /api/assistant/tts and expressive tag helpers."""

from __future__ import annotations

import base64
import io
import wave

from fastapi.testclient import TestClient
import httpx

import api
from ai import tts as ai_tts
import security


def _bypass_auth(monkeypatch) -> None:
    monkeypatch.setitem(api.app.dependency_overrides, security.require_api_auth, lambda: None)


def test_contextual_tag_insertion_rules() -> None:
    # Prepends <sigh> before self-correction/apology clauses
    tagged_sorry = ai_tts.insert_contextual_expressive_tag("That link failed. Sorry, let me check another source.")
    assert tagged_sorry == "That link failed. <sigh> Sorry, let me check another source."

    tagged_actually = ai_tts.insert_contextual_expressive_tag("Actually, that movie came out in 2014.")
    assert tagged_actually == "<sigh> Actually, that movie came out in 2014."

    # Appends <chuckle> at end of light parenthetical aside when no sigh triggered
    tagged_aside = ai_tts.insert_contextual_expressive_tag(
        "Here are three comfort watches (assuming you don't cry at Pixar intros)."
    )
    assert tagged_aside == "Here are three comfort watches (assuming you don't cry at Pixar intros <chuckle>)."

    # Skips numeric / URL parentheticals
    untouched_year = ai_tts.insert_contextual_expressive_tag("Interstellar (2014) is saved in your list.")
    assert untouched_year == "Interstellar (2014) is saved in your list."

    # Leaves already tagged text completely untouched (max 1 tag rule)
    already_tagged = "Well <sigh>, that didn't work. But <laugh> we can try again."
    assert ai_tts.insert_contextual_expressive_tag(already_tagged) == already_tagged


def test_post_assistant_tts_returns_wav_and_uses_lru_cache(monkeypatch) -> None:
    _bypass_auth(monkeypatch)
    ai_tts.reset_tts_cache()
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    client = TestClient(api.app)
    orig_client = httpx.Client
    call_count = 0
    seen_payloads: list[dict] = []

    pcm_samples = b"\x01\x00" * 4800  # 0.2s @ 24kHz mono 16-bit PCM

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        assert str(req.url).endswith("/gemini-3.8-flash-tts:generateContent")
        assert req.headers.get("x-goog-api-key") == "test-gemini-key"
        import json
        body = json.loads(req.content.decode("utf-8"))
        seen_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "audio/L16;codec=pcm;rate=24000",
                                        "data": base64.b64encode(pcm_samples).decode("ascii"),
                                    }
                                }
                            ]
                        }
                    }
                ]
            },
            request=req,
        )

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(ai_tts, "httpx", type("M", (), {"Client": lambda *a, **kw: orig_client(transport=transport)})())

    r1 = client.post(
        "/api/assistant/tts",
        json={"text": "Here is your watchlist update (just three short videos).", "voice": "Aoede", "speed": 1.0},
    )
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["mime_type"] == "audio/wav"
    assert body1["duration_estimate_ms"] == 200
    wav_bytes = base64.b64decode(body1["audio_base64"])
    assert wav_bytes[:4] == b"RIFF"
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
    assert call_count == 1
    assert "<chuckle>" in seen_payloads[0]["contents"][0]["parts"][0]["text"]

    # Second identical request hits LRU cache without calling Gemini again
    r2 = client.post(
        "/api/assistant/tts",
        json={"text": "Here is your watchlist update (just three short videos).", "voice": "Aoede", "speed": 1.0},
    )
    assert r2.status_code == 200
    assert r2.json() == body1
    assert call_count == 1


def test_post_assistant_tts_returns_503_without_retrying_on_failure(monkeypatch) -> None:
    _bypass_auth(monkeypatch)
    ai_tts.reset_tts_cache()
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    client = TestClient(api.app)
    orig_client = httpx.Client
    attempts = 0

    def fail_handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500, json={"error": "upstream boom"}, request=req)

    transport = httpx.MockTransport(fail_handler)
    monkeypatch.setattr(ai_tts, "httpx", type("M", (), {"Client": lambda *a, **kw: orig_client(transport=transport)})())

    resp = client.post("/api/assistant/tts", json={"text": "Hello from Laterbox."})
    assert resp.status_code == 503
    assert resp.json() == {"error": "tts_unavailable"}
    assert attempts == 1  # Never retries on failure

    # Missing API key also returns 503 tts_unavailable
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    resp_nokey = client.post("/api/assistant/tts", json={"text": "Hello without key."})
    assert resp_nokey.status_code == 503
    assert resp_nokey.json() == {"error": "tts_unavailable"}
    assert ("POST", "/api/assistant/tts") in security.GUEST_ALLOWED_ROUTES
