"""Tests for streaming AI orchestrator, Google Search grounding, capability awareness, and action approval handshake."""

from __future__ import annotations

import json
from typing import Any, Dict, List
from unittest.mock import patch

from fastapi.testclient import TestClient

import api
from ai import orchestrator


def _parse_sse_events(body: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = None
        ev_data = None
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                ev_data = json.loads(line[5:].strip())
        if ev_name is not None:
            events.append({"event": ev_name, "data": ev_data})
    return events


def test_action_classification_and_destructive_guardrails():
    assert orchestrator.classify_action_approval({"type": "OPEN_DOWNLOADS"}, []) == ("NAVIGATION_DISCOVERY", False)
    assert orchestrator.classify_action_approval({"type": "OPEN_MOVIE_PLAYER"}, []) == ("PLAYBACK_CONTROL", False)

    # Library management requires approval until category is granted
    assert orchestrator.classify_action_approval({"type": "TOGGLE_MOVIE_WATCHLIST"}, []) == ("LIBRARY_MANAGEMENT", True)
    assert orchestrator.classify_action_approval({"type": "TOGGLE_MOVIE_WATCHLIST"}, ["LIBRARY_MANAGEMENT"]) == ("LIBRARY_MANAGEMENT", False)

    # Destructive actions ALWAYS require approval even when category is granted
    assert orchestrator.classify_action_approval(
        {"type": "DELETE_DOWNLOAD"}, ["LIBRARY_MANAGEMENT", "CONVERSATION_MANAGEMENT"]
    ) == ("LIBRARY_MANAGEMENT", True)
    assert orchestrator.classify_action_approval(
        {"type": "DELETE_CONVERSATION"}, ["CONVERSATION_MANAGEMENT"]
    ) == ("CONVERSATION_MANAGEMENT", True)


def test_chat_stream_emits_structured_sse_events_and_strips_actions(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeTestKey1234567890")

    chunk1 = json.dumps({
        "candidates": [{
            "content": {"parts": [{"text": "Here is what I found. "}]},
            "groundingMetadata": {
                "groundingChunks": [{"web": {"uri": "https://www.imdb.com/title/tt1375666/", "title": "Inception - IMDb"}}]
            },
        }]
    })
    chunk2 = json.dumps({
        "candidates": [{
            "content": {
                "parts": [{
                    "text": 'Try watching Inception tonight.\n\n[ACTIONS]\n[{"type":"TOGGLE_MOVIE_WATCHLIST","providerId":"moviebox","titleId":"99","add":true,"title":"Inception"}]\n[/ACTIONS]'
                }]
            },
            "finishReason": "STOP",
        }]
    })
    sse_lines = [f"data: {chunk1}", f"data: {chunk2}", "data: [DONE]"]

    class _FakeStreamResp:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            for l in sse_lines:
                yield l

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, *args, **kwargs):
            # Assert Google Search tool is passed cleanly when enableWebSearch=True
            payload = kwargs.get("json") or {}
            assert payload.get("tools") == [{"google_search": {}}]
            return _FakeStreamResp()

    with patch("ai.orchestrator.httpx.AsyncClient", _FakeAsyncClient), patch(
        "ai.orchestrator._maybe_fetch_catalog_context", return_value=""
    ):
        client = TestClient(api.app)
        resp = client.post(
            "/ai/v1/chat/stream",
            headers={"X-API-Key": "test-key"},
            json={
                "conversationId": "conv_1",
                "messages": [{"role": "user", "text": "When did Inception come out? Add it to my watchlist"}],
                "grantedCategories": [],
                "enableWebSearch": True,
            },
        )

    assert resp.status_code == 200
    events = _parse_sse_events(resp.text)
    names = [e["event"] for e in events]
    assert "response_start" in names
    assert "text_delta" in names
    assert "action_proposed" in names
    assert "approval_required" in names
    assert "response_complete" in names

    complete = next(e["data"] for e in events if e["event"] == "response_complete")
    assert "[ACTIONS]" not in complete["displayText"]
    assert complete["webGrounded"] is True
    assert complete["groundingSources"][0]["url"] == "https://www.imdb.com/title/tt1375666/"
    assert len(complete["actions"]) == 1


def test_chat_action_result_handshake(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")
    client = TestClient(api.app)
    resp = client.post(
        "/ai/v1/chat/action-result",
        headers={"X-API-Key": "test-key"},
        json={
            "conversationId": "conv_1",
            "actionId": "act_0_toggle",
            "actionType": "TOGGLE_MOVIE_WATCHLIST",
            "category": "LIBRARY_MANAGEMENT",
            "status": "executed",
            "detail": "Added Inception to watchlist",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["accepted"] is True
    assert body["actionId"] == "act_0_toggle"
    assert body["followUpMessage"] == "Added Inception to watchlist"

    # Denied or failed outcomes remain honest and inject into subsequent turn context
    deny_resp = client.post(
        "/ai/v1/chat/action-result",
        headers={"X-API-Key": "test-key"},
        json={
            "conversationId": "conv_1",
            "actionType": "DELETE_DOWNLOAD",
            "category": "LIBRARY_MANAGEMENT",
            "status": "denied",
            "detail": "",
        },
    )
    assert deny_resp.status_code == 200
    assert "not allowed" in deny_resp.json()["followUpMessage"].lower()
    ctx = orchestrator.get_recent_action_context("conv_1")
    assert "TOGGLE_MOVIE_WATCHLIST status=executed" in ctx
    assert "DELETE_DOWNLOAD status=denied" in ctx


def test_recent_action_results_survive_backend_restart_via_client_receipts():
    orchestrator._RECENT_ACTION_RESULTS.clear()
    client_receipts = [
        orchestrator.RecentActionReceipt(
            actionId="act_1",
            actionType="OPEN_MOVIES_HOME",
            status="executed",
            detail="Opened Movies & TV",
        ),
        orchestrator.RecentActionReceipt(
            actionId="act_2",
            actionType="OPEN_MOVIE_PLAYER",
            status="failed",
            detail="Player launch failed",
        ),
    ]
    ctx = orchestrator.get_recent_action_context("conv_restart", client_receipts=client_receipts)
    assert "action=OPEN_MOVIES_HOME status=executed detail=Opened Movies & TV id=act_1" in ctx
    assert "action=OPEN_MOVIE_PLAYER status=failed detail=Player launch failed id=act_2" in ctx


def test_chat_stream_falls_back_when_google_search_or_model_returns_429_or_503(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeTestKey1234567890")

    calls: List[Dict[str, Any]] = []
    sleeps: List[float] = []

    async def _fake_sleep(secs: float):
        sleeps.append(secs)

    chunk_ok = json.dumps({
        "candidates": [{
            "content": {"parts": [{"text": "Hello from fallback."}]},
            "finishReason": "STOP",
        }]
    })

    class _FakeResp:
        def __init__(self, status_code: int, body: str = "", lines: List[str] | None = None):
            self.status_code = status_code
            self._body = body.encode()
            self._lines = lines or []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aread(self):
            return self._body

        async def aiter_lines(self):
            for l in self._lines:
                yield l

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method, url, **kwargs):
            payload = kwargs.get("json") or {}
            calls.append({"url": url, "has_tools": "tools" in payload})
            idx = len(calls)
            if idx == 1:
                # Grounded request hits 429 quota limit -> immediately retries ungrounded
                return _FakeResp(429, '{"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}')
            if idx == 2:
                # Primary model ungrounded hits transient 503 -> backs off & tries fallback model
                return _FakeResp(503, '{"error":{"code":503,"status":"UNAVAILABLE"}}')
            return _FakeResp(200, lines=[f"data: {chunk_ok}", "data: [DONE]"])

    with patch("ai.orchestrator.httpx.AsyncClient", _FakeAsyncClient), patch(
        "ai.orchestrator.asyncio.sleep", _fake_sleep
    ), patch("ai.orchestrator._maybe_fetch_catalog_context", return_value=""):
        client = TestClient(api.app)
        resp = client.post(
            "/ai/v1/chat/stream",
            headers={"X-API-Key": "test-key"},
            json={
                "conversationId": "conv_fallback",
                "messages": [{"role": "user", "text": "Recommend something good"}],
                "enableWebSearch": True,
            },
        )

    assert resp.status_code == 200
    events = _parse_sse_events(resp.text)
    assert any(e["event"] == "response_complete" for e in events)
    complete = next(e["data"] for e in events if e["event"] == "response_complete")
    assert complete["displayText"] == "Hello from fallback."
    assert len(calls) == 3
    assert calls[0]["has_tools"] is True
    assert calls[1]["has_tools"] is False
    assert calls[2]["has_tools"] is False
    assert sleeps == [0.4]


def test_chat_stream_allows_guest_auth_route():
    import security

    assert ("POST", "/ai/v1/chat/stream") in security.GUEST_ALLOWED_ROUTES


