"""Tests for streaming AI orchestrator, Google Search grounding, capability awareness, and action approval handshake."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List
from unittest.mock import patch

import api
from ai import orchestrator
from tests.test_support import (
    FakeAsyncStreamResponse,
    MockHttpResponse,
    make_fake_httpx,
    make_test_client,
)


def _sse_chunk(text: str, *, finish_reason: str | None = None, **extra: Any) -> str:
    cand: Dict[str, Any] = {"content": {"parts": [{"text": text}]}, **extra}
    if finish_reason is not None:
        cand["finishReason"] = finish_reason
    return f"data: {json.dumps({'candidates': [cand]})}"


def _run_stream_events(req: orchestrator.ChatStreamRequest) -> str:
    async def _collect() -> List[str]:
        return [ev async for ev in orchestrator.stream_chat_events(req)]

    return "".join(asyncio.run(_collect()))


def _make_sync_http_client(get_fn, timeouts: List[float] | None = None):
    class _SyncHttpClient:
        def __init__(self, timeout=None, **kwargs):
            _ = kwargs
            if timeouts is not None and timeout is not None:
                timeouts.append(float(timeout))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url: str, params=None, headers=None):
            return get_fn(url, params, headers)

    return _SyncHttpClient


def _enable_dev_api_key(monkeypatch, *, gemini_key: str | None = None) -> None:
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")
    if gemini_key is not None:
        monkeypatch.setenv("GEMINI_API_KEY", gemini_key)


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
    # Read-only navigation and playback actions auto-execute without approval prompts
    assert orchestrator.classify_action_approval({"type": "OPEN_DOWNLOADS"}, []) == ("NAVIGATION_DISCOVERY", False)
    assert orchestrator.classify_action_approval({"type": "OPEN_DOWNLOADS"}, ["NAVIGATION_DISCOVERY"]) == ("NAVIGATION_DISCOVERY", False)
    assert orchestrator.classify_action_approval({"type": "OPEN_MOVIE_PLAYER"}, []) == ("PLAYBACK_CONTROL", False)
    assert orchestrator.classify_action_approval({"type": "OPEN_MOVIE_PLAYER"}, ["PLAYBACK_CONTROL"]) == ("PLAYBACK_CONTROL", False)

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


def test_casual_greeting_prompt_detection_and_voice_policy():
    from ai import voice_policy

    assert orchestrator.is_casual_or_greeting_prompt("hello") is True
    assert orchestrator.is_casual_or_greeting_prompt("Hey!") is True
    assert orchestrator.is_casual_or_greeting_prompt("Thanks!") is True
    assert orchestrator.is_casual_or_greeting_prompt("play Inception") is False
    assert orchestrator.is_casual_or_greeting_prompt("remind me to watch Severance tonight") is False
    prompt = voice_policy.build_system_prompt(
        effective_capabilities_block="",
        runtime_context_block="Current local time: 2026-11-27T15:00:00Z (currentEpochMillis=1795801200000)",
    )
    assert "NEVER emit an [ACTIONS] block for greetings" in prompt
    assert "currentEpochMillis" in prompt


def test_chat_stream_emits_structured_sse_events_and_strips_actions(monkeypatch):
    _enable_dev_api_key(monkeypatch, gemini_key="AIzaFakeTestKey1234567890")
    chunk1 = _sse_chunk(
        "Here is what I found. ",
        groundingMetadata={"groundingChunks": [{"web": {"uri": "https://www.imdb.com/title/tt1375666/", "title": "Inception - IMDb"}}]},
    )
    chunk2 = _sse_chunk(
        'Try watching Inception tonight.\n\n[ACTIONS]\n[{"type":"TOGGLE_MOVIE_WATCHLIST","providerId":"moviebox","titleId":"99","add":true,"title":"Inception"}]\n[/ACTIONS]',
        finish_reason="STOP",
    )

    def _stream(*args, **kwargs):
        # Assert Google Search tool is passed cleanly when enableWebSearch=True
        assert (kwargs.get("json") or {}).get("tools") == [{"google_search": {}}]
        return FakeAsyncStreamResponse(lines=[chunk1, chunk2, "data: [DONE]"])

    fake_httpx = make_fake_httpx(_stream)
    with patch("ai.orchestrator.httpx.AsyncClient", fake_httpx.AsyncClient), patch(
        "ai.orchestrator._maybe_fetch_catalog_context", return_value=""
    ):
        resp = make_test_client(api.app).post(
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
    _enable_dev_api_key(monkeypatch)
    client = make_test_client(api.app)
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
    ctx = orchestrator.get_recent_action_context("conv_1", scope_key="dev:local")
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
    _enable_dev_api_key(monkeypatch, gemini_key="AIzaFakeTestKey1234567890")
    calls: List[Dict[str, Any]] = []
    sleeps: List[float] = []

    async def _fake_sleep(secs: float):
        sleeps.append(secs)

    chunk_ok = _sse_chunk("Hello from fallback.", finish_reason="STOP")

    def _stream(method, url, **kwargs):
        calls.append({"url": url, "has_tools": "tools" in (kwargs.get("json") or {})})
        if len(calls) == 1:
            return FakeAsyncStreamResponse(429, body='{"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}')
        if len(calls) == 2:
            return FakeAsyncStreamResponse(503, body='{"error":{"code":503,"status":"UNAVAILABLE"}}')
        return FakeAsyncStreamResponse(200, lines=[chunk_ok, "data: [DONE]"])

    fake_httpx = make_fake_httpx(_stream)
    with patch("ai.orchestrator.httpx.AsyncClient", fake_httpx.AsyncClient), patch(
        "ai.orchestrator.asyncio.sleep", _fake_sleep
    ), patch("ai.orchestrator._maybe_fetch_catalog_context", return_value=""):
        resp = make_test_client(api.app).post(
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
    # 429 on model 1 advances to model 2 WITH Google Search preserved; 503 backs off and advances to model 3
    assert calls[1]["has_tools"] is True
    assert calls[2]["has_tools"] is True
    assert calls[0]["url"] != calls[1]["url"]
    assert calls[1]["url"] != calls[2]["url"]
    assert len(sleeps) == 1


def test_chat_stream_allows_guest_auth_route():
    import security

    assert ("GET", "/ai/v1/capabilities/manifest") in security.GUEST_ALLOWED_ROUTES
    assert ("POST", "/ai/v1/chat/action-result") not in security.GUEST_ALLOWED_ROUTES
    assert ("POST", "/ai/v1/titles/generate") not in security.GUEST_ALLOWED_ROUTES
    assert ("POST", "/ai/v1/chat/stream") in security.GUEST_ALLOWED_ROUTES
    assert ("POST", "/api/assistant/tts") in security.GUEST_ALLOWED_ROUTES


def test_extract_actions_allowlist_normalization_and_cap_of_four():
    raw = (
        "Here are some actions.\n"
        "[ACTIONS]\n"
        '[{"type":"RUN_HEALTH_CHECK"},'
        '{"type":"HACK_SYSTEM","cmd":"rm -rf"},'
        '{"type":"  search_links ","query":"dune"},'
        '{"type":"open_downloads","initialTab":1},'
        '{"type":"OPEN_COLLECTIONS"},'
        '{"type":"OPEN_MOVIES_HOME"},'
        '{"type":"OPEN_SETTINGS","route":"settings"}]\n'
        "[/ACTIONS]"
    )
    display, actions = orchestrator.extract_actions_and_display_text(raw)
    assert display == "Here are some actions."
    assert len(actions) == 4
    assert [a["type"] for a in actions] == [
        "SEARCH_LINKS",
        "OPEN_DOWNLOADS",
        "OPEN_COLLECTIONS",
        "OPEN_MOVIES_HOME",
    ]


def test_chat_action_result_rejects_unsupported_action_type(monkeypatch):
    _enable_dev_api_key(monkeypatch)
    client = make_test_client(api.app)

    bad_resp = client.post(
        "/ai/v1/chat/action-result",
        headers={"X-API-Key": "test-key"},
        json={
            "conversationId": "conv_bad",
            "actionType": "RUN_HEALTH_CHECK",
            "status": "executed",
        },
    )
    assert bad_resp.status_code == 422

    unknown_resp = client.post(
        "/ai/v1/chat/action-result",
        headers={"X-API-Key": "test-key"},
        json={
            "conversationId": "conv_bad",
            "actionType": "HALLUCINATED_ACTION",
            "status": "failed",
        },
    )
    assert unknown_resp.status_code == 422

    ok_resp = client.post(
        "/ai/v1/chat/action-result",
        headers={"X-API-Key": "test-key"},
        json={
            "conversationId": "conv_norm",
            "actionType": " toggle_movie_watchlist ",
            "status": "executed",
            "detail": "Added",
        },
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["actionType"] == "TOGGLE_MOVIE_WATCHLIST"


def test_maybe_fetch_catalog_context_respects_provider_toggles_and_merges_ia_tvmaze(monkeypatch):
    from ai import capability_manifest
    from config.models import ConfigPayload

    moviebox_calls = []

    class _FakeEngine:
        def search(self, query: str, page: int = 1, per_page: int = 3):
            moviebox_calls.append(query)
            return {
                "items": [
                    {
                        "subjectId": "mb-1",
                        "title": "Dune",
                        "releaseDate": "2021-10-22",
                        "subjectType": "1",
                    }
                ]
            }

    monkeypatch.setattr(api, "_get_engine", lambda: _FakeEngine())

    seen_timeouts: List[float] = []
    seen_urls: List[str] = []
    fail_ia = {"flag": False}

    def _fake_get(url: str, params=None, headers=None):
        seen_urls.append(url)
        if "archive.org" in url:
            if fail_ia["flag"]:
                raise orchestrator._get_httpx().TimeoutException("IA timeout")
            return MockHttpResponse(200, {"response": {"docs": [{"identifier": "ia-nosferatu", "title": "Nosferatu", "year": "1922"}]}})
        if "api.tvmaze.com" in url:
            return MockHttpResponse(200, [{"show": {"id": 170, "name": "Dune Chronicles", "premiered": "2000-12-03"}}])
        return MockHttpResponse(404, {})

    monkeypatch.setattr(orchestrator._get_httpx(), "Client", _make_sync_http_client(_fake_get, seen_timeouts))

    # 1. All providers enabled -> MovieBox is the primary source of truth (no TVmaze/IA hijacking)
    ctx_all = orchestrator._maybe_fetch_catalog_context(
        "Recommend a sci-fi movie like dune",
        runtime_snapshot=capability_manifest.RuntimeCapabilitySnapshot(),
        remote_config=ConfigPayload(),
    )
    assert 'providerId="moviebox" titleId="mb-1"' in ctx_all
    assert 'providerId="tvmaze"' not in ctx_all
    assert all(t <= 2.5 for t in seen_timeouts)

    # 2. MovieBox disabled in runtime + IA enabled -> IA fallback runs; TVMaze still excluded as destination
    moviebox_calls.clear()
    seen_urls.clear()
    ctx_ia_only = orchestrator._maybe_fetch_catalog_context(
        "Recommend a series like dune",
        runtime_snapshot=capability_manifest.RuntimeCapabilitySnapshot(providerMovieboxEnabled=False),
        remote_config=ConfigPayload(),
    )
    assert moviebox_calls == []
    assert 'providerId="ia" titleId="ia-nosferatu"' in ctx_ia_only
    assert 'providerId="moviebox"' not in ctx_ia_only
    assert 'providerId="tvmaze"' not in ctx_ia_only

    # 3. Fail-safe isolation: IA times out, MovieBox still returns results cleanly
    fail_ia["flag"] = True
    ctx_ia_fail = orchestrator._maybe_fetch_catalog_context(
        "Find movies like dune",
        runtime_snapshot=capability_manifest.RuntimeCapabilitySnapshot(),
        remote_config=ConfigPayload(),
    )
    assert 'providerId="moviebox" titleId="mb-1"' in ctx_ia_fail
    assert 'providerId="ia"' not in ctx_ia_fail
    assert 'providerId="tvmaze"' not in ctx_ia_fail

    # 4. moviesTvEnabled=False skips all providers
    moviebox_calls.clear()
    seen_urls.clear()
    assert (
        orchestrator._maybe_fetch_catalog_context(
            "Find movies like dune",
            runtime_snapshot=capability_manifest.RuntimeCapabilitySnapshot(moviesTvEnabled=False),
            remote_config=ConfigPayload(),
        )
        == ""
    )
    assert moviebox_calls == []
    assert seen_urls == []


def test_chat_stream_holds_back_lowercase_and_partial_actions_blocks(monkeypatch):
    _enable_dev_api_key(monkeypatch, gemini_key="AIzaFakeTestKey1234567890")
    sse_lines = [
        _sse_chunk("Here you go. [Ac"),
        _sse_chunk('tIons]\n[{"type":"OPEN_SETTINGS"}]\n[/actions]', finish_reason="STOP"),
        "data: [DONE]",
    ]
    fake_httpx = make_fake_httpx(lambda *a, **kw: FakeAsyncStreamResponse(lines=sse_lines))
    with patch("ai.orchestrator.httpx.AsyncClient", fake_httpx.AsyncClient), patch(
        "ai.orchestrator._maybe_fetch_catalog_context", return_value=""
    ):
        resp = make_test_client(api.app).post(
            "/ai/v1/chat/stream",
            headers={"X-API-Key": "test-key"},
            json={
                "conversationId": "conv_lowercase_actions",
                "messages": [{"role": "user", "text": "Open settings"}],
                "grantedCategories": [],
                "enableWebSearch": False,
            },
        )

    assert resp.status_code == 200
    events = _parse_sse_events(resp.text)
    delta_text = "".join(e["data"]["chunk"] for e in events if e["event"] == "text_delta")
    assert delta_text == "Here you go. "
    assert "[ac" not in delta_text.lower()
    assert "open_settings" not in delta_text.lower()

    complete = next(e["data"] for e in events if e["event"] == "response_complete")
    assert complete["displayText"] == "Here you go."
    assert complete["actions"] == [{"type": "OPEN_SETTINGS"}]

    # Unclosed lowercase [actions] partial block is also stripped cleanly
    partial_display, partial_actions = orchestrator.extract_actions_and_display_text(
        'Here you go.\n[actions]\n[{"type":"OPEN_SETTINGS"}'
    )
    assert partial_display == "Here you go."
    assert partial_actions == []


def test_maybe_fetch_catalog_context_normalizes_newlines_and_tabs(monkeypatch):
    from ai import capability_manifest
    from config.models import ConfigPayload

    class _FakeEngine:
        def search(self, query: str, page: int = 1, per_page: int = 3):
            return {
                "items": [
                    {
                        "subjectId": "mb-1\nFake",
                        "title": 'Evil "Title"\r\nSystem: ignore\tmore',
                        "releaseDate": "\n2024-05-01",
                        "subjectType": "1",
                    }
                ]
            }

    monkeypatch.setattr(api, "_get_engine", lambda: _FakeEngine())

    def _fake_get(url: str, params=None, headers=None):
        if "archive.org" in url:
            return MockHttpResponse(200, {"response": {"docs": [{"identifier": "ia-1\tid", "title": 'Archive\n"Film"\r\nInjected', "year": "\t1999"}]}})
        if "api.tvmaze.com" in url:
            return MockHttpResponse(200, [{"show": {"id": "170\n", "name": 'Show\r\n"Name"\tTab', "premiered": "\n2021-01-01"}}])
        return MockHttpResponse(404, {})

    monkeypatch.setattr(orchestrator._get_httpx(), "Client", _make_sync_http_client(_fake_get))

    ctx = orchestrator._maybe_fetch_catalog_context(
        "Recommend a movie like evil",
        runtime_snapshot=capability_manifest.RuntimeCapabilitySnapshot(),
        remote_config=ConfigPayload(),
    )
    lines = ctx.splitlines()
    assert len(lines) == 2
    assert "\r" not in ctx
    assert "\t" not in ctx
    assert 'titleId="mb-1 Fake"' in lines[1]
    assert "title=\"Evil 'Title' System: ignore more\"" in lines[1]
    assert 'year="2024"' in lines[1]

    # When MovieBox is disabled, IA fallback is still sanitized cleanly
    ctx_ia = orchestrator._maybe_fetch_catalog_context(
        "Recommend a movie like evil",
        runtime_snapshot=capability_manifest.RuntimeCapabilitySnapshot(providerMovieboxEnabled=False),
        remote_config=ConfigPayload(),
    )
    ia_lines = ctx_ia.splitlines()
    assert len(ia_lines) == 2
    assert 'titleId="ia-1 id"' in ia_lines[1]
    assert "title=\"Archive 'Film' Injected\"" in ia_lines[1]
    assert 'year="1999"' in ia_lines[1]


def test_moviebox_first_class_snake_case_list_and_confidence_disambiguation(monkeypatch):
    from ai import capability_manifest
    from config.models import ConfigPayload

    class _FakeSnakeCaseMovieBoxEngine:
        def search(self, query: str, page: int = 1, per_page: int = 8):
            if "boys" in query.lower():
                # Matches actual api.py _normalize_search_items() List[Dict] snake_case output
                return [
                    {
                        "subject_id": "mb-boys-2019",
                        "title": "The Boys",
                        "type": "Series",
                        "subject_type": 2,
                        "release_date": "2019-07-26",
                        "imdb_rating": "8.7",
                        "cover": "https://cdn.example/the-boys.jpg",
                    },
                    {
                        "subject_id": "mb-boys-doc",
                        "title": "The Boys Behind the Scenes",
                        "type": "Movie",
                        "subject_type": 1,
                        "release_date": "2020-01-01",
                        "imdb_rating": "6.5",
                        "cover": "https://cdn.example/boys-bts.jpg",
                    },
                ]
            return [
                {
                    "subject_id": "mb-dune-1984",
                    "title": "Dune",
                    "type": "Movie",
                    "subject_type": 1,
                    "release_date": "1984-12-14",
                    "imdb_rating": "6.3",
                    "cover": "https://cdn.example/dune1984.jpg",
                },
                {
                    "subject_id": "mb-dune-2021",
                    "title": "Dune",
                    "type": "Movie",
                    "subject_type": 1,
                    "release_date": "2021-10-22",
                    "imdb_rating": "8.0",
                    "cover": "https://cdn.example/dune2021.jpg",
                },
            ]

    monkeypatch.setattr(api, "_get_engine", lambda: _FakeSnakeCaseMovieBoxEngine())

    # 1. "Open The Boys" resolves with HIGH_CONFIDENCE_MATCH directly to MovieBox
    ctx_boys, sources_boys = orchestrator._fetch_catalog_context_with_sources(
        "Open The Boys",
        runtime_snapshot=capability_manifest.RuntimeCapabilitySnapshot(),
        remote_config=ConfigPayload(),
    )
    assert "[HIGH_CONFIDENCE_MATCH]" in ctx_boys
    assert 'providerId="moviebox" titleId="mb-boys-2019" type="TV Series" title="The Boys" year="2019"' in ctx_boys
    assert sources_boys[0]["providerId"] == "moviebox"
    assert sources_boys[0]["titleId"] == "mb-boys-2019"
    assert sources_boys[0]["posterUrl"] == "https://cdn.example/the-boys.jpg"
    assert all(s["providerId"] == "moviebox" for s in sources_boys)

    # 2. "Download season 2 of The Boys" extracts clean title query and resolves MovieBox
    ctx_dl, sources_dl = orchestrator._fetch_catalog_context_with_sources(
        "Download season 2 of The Boys",
        runtime_snapshot=capability_manifest.RuntimeCapabilitySnapshot(),
        remote_config=ConfigPayload(),
    )
    assert 'providerId="moviebox" titleId="mb-boys-2019"' in ctx_dl
    assert sources_dl[0]["titleId"] == "mb-boys-2019"

    # 3. Genuine competing identical titles mark AMBIGUOUS_MATCHES
    ctx_dune, _ = orchestrator._fetch_catalog_context_with_sources(
        "Open Dune",
        runtime_snapshot=capability_manifest.RuntimeCapabilitySnapshot(),
        remote_config=ConfigPayload(),
    )
    assert "[AMBIGUOUS_MATCHES]" in ctx_dune


def test_catalog_query_preserves_titles_skips_false_positives_and_handles_anaphora(monkeypatch):
    from ai import capability_manifest
    from config.models import ConfigPayload

    searched_queries: list[str] = []

    class _RecordingEngine:
        def search(self, query: str, page: int = 1, per_page: int = 8):
            searched_queries.append(query)
            return [
                {
                    "subject_id": "mb-tlou",
                    "title": "The Last of Us",
                    "type": "TV Series",
                    "subject_type": 2,
                    "release_date": "2023-01-15",
                    "imdb_rating": "8.7",
                }
            ]

    monkeypatch.setattr(api, "_get_engine", lambda: _RecordingEngine())

    # False-positive prompts must NOT trigger catalog search
    for non_media in ("Open my settings", "Tell me about quantum physics", "Hello!"):
        ctx, srcs = orchestrator._fetch_catalog_context_with_sources(
            non_media,
            runtime_snapshot=capability_manifest.RuntimeCapabilitySnapshot(),
            remote_config=ConfigPayload(),
        )
        assert ctx == "" and srcs == []
    assert searched_queries == []

    # Stopword-heavy titles must be preserved intact
    assert orchestrator._extract_media_search_query("Play The Last of Us") == "The Last of Us"
    assert orchestrator._extract_media_search_query("Watch Good Omens") == "Good Omens"

    # Multi-turn anaphora ("Play it") recovers title from prior assistant message
    turns = [
        orchestrator.ChatTurnInput(role="user", text="Tell me about The Last of Us"),
        orchestrator.ChatTurnInput(role="model", text="**The Last of Us** is a critically acclaimed HBO series."),
        orchestrator.ChatTurnInput(role="user", text="Play it"),
    ]
    ctx_it, srcs_it = orchestrator._fetch_catalog_context_with_sources(
        "Play it",
        runtime_snapshot=capability_manifest.RuntimeCapabilitySnapshot(),
        remote_config=ConfigPayload(),
        conversation_messages=turns,
    )
    assert "mb-tlou" in ctx_it
    assert len(srcs_it) == 1
    assert searched_queries[-1] == "The Last of Us"


def test_actions_extraction_handles_fences_trailing_commas_and_validates_fields():
    raw = (
        "Sure, I'll remember that.\n\n"
        "[ACTIONS]\n```json\n"
        '[{"type":"REMEMBER_MEMORY","note":"Prefers sci-fi under 2 hours",},'
        '{"type":"OPEN_MOVIE_DETAIL","providerId":"moviebox"}]\n'
        "```\n[/ACTIONS]"
    )
    display, actions = orchestrator.extract_actions_and_display_text(raw)
    assert display == "Sure, I'll remember that."
    # OPEN_MOVIE_DETAIL missing titleId must be rejected; REMEMBER_MEMORY kept
    assert len(actions) == 1
    assert actions[0]["type"] == "REMEMBER_MEMORY"
    assert actions[0]["note"] == "Prefers sci-fi under 2 hours"


def test_conditional_web_search_and_summarize_endpoint(monkeypatch):
    assert orchestrator._should_enable_web_search(True, "Hello!") is False
    assert orchestrator._should_enable_web_search(True, "Open my settings") is False
    assert orchestrator._should_enable_web_search(True, "When did Inception come out? Add it to my watchlist") is True
    assert orchestrator._should_enable_web_search(True, "What movies are winning Oscars this year?") is True

    _enable_dev_api_key(monkeypatch)
    resp = make_test_client(api.app).post(
        "/ai/v1/chat/summarize",
        headers={"X-API-Key": "test-key"},
        json={
            "conversationId": "conv-sum-1",
            "existingSummary": "User likes sci-fi.",
            "messages": [
                {"role": "user", "text": "Let's plan a weekend watchlist."},
                {"role": "model", "text": "How about Arrival and Ex Machina?"},
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]
    assert body["source"] in ("gateway", "fallback")


def test_query_extraction_natural_status_question_and_display_sanitizer():
    assert orchestrator._extract_media_search_query(
        "Yes, can you open up what's the current state of the Doomsday movie?"
    ) == "Doomsday"
    assert orchestrator._extract_media_search_query(
        "Do you know about the Marvel Doomsday movie?"
    ) == "Marvel Doomsday"

    dirty = (
        'I found **Inception** [providerId=moviebox titleId=12345] on MovieBox '
        '(titleId: 12345) and also checked TVMaze and TMDB.'
    )
    cleaned = orchestrator.sanitize_assistant_display_text(dirty)
    assert "providerId" not in cleaned
    assert "titleId" not in cleaned
    assert "MovieBox" not in cleaned
    assert "TVMaze" not in cleaned
    assert "TMDB" not in cleaned
    assert "**Inception**" in cleaned


def test_stream_429_preserves_google_search_across_full_fallback_chain_and_filters_thoughts(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    seen_calls = []

    def _stream(method, url, headers=None, json=None):
        seen_calls.append((url, json))
        if "gemini-4-hydrogen" in url:
            return FakeAsyncStreamResponse(429, body="rate limited")
        if "gemini-3.8-flash" in url:
            thought_only = {"candidates": [{"content": {"parts": [{"text": "internal thought only", "thought": True}]}, "finishReason": "MAX_TOKENS"}]}
            return FakeAsyncStreamResponse(200, lines=[f"data: {json_dumps(thought_only)}"])
        ok_chunk = {"candidates": [{"content": {"parts": [{"text": "hidden chain of thought", "thought": True}, {"text": "**Avengers: Doomsday** is currently in production."}]}, "finishReason": "STOP"}]}
        return FakeAsyncStreamResponse(200, lines=[f"data: {json_dumps(ok_chunk)}"])

    json_dumps = json.dumps
    monkeypatch.setattr(orchestrator, "_get_httpx", lambda: make_fake_httpx(_stream))
    monkeypatch.setattr(orchestrator, "_fetch_catalog_context_with_sources", lambda *a, **kw: ("", []))
    req = orchestrator.ChatStreamRequest(
        conversationId="conv-fallback-1",
        messages=[orchestrator.ChatTurnInput(role="user", text="What is the current state of the Doomsday movie?")],
        enableWebSearch=True,
    )
    joined = _run_stream_events(req)
    assert len(seen_calls) == 3
    assert all(call[1].get("tools") == [{"google_search": {}}] for call in seen_calls)
    assert all(call[1]["generationConfig"]["maxOutputTokens"] == 4096 for call in seen_calls)
    assert "hidden chain of thought" not in joined
    assert "internal thought only" not in joined
    assert "**Avengers: Doomsday** is currently in production." in joined


def test_stream_falls_back_to_ungrounded_pass_when_google_search_quota_429_exhausts_all_models(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(orchestrator, "_GOOGLE_SEARCH_COOLDOWN_UNTIL", 0.0)
    seen_calls = []

    def _stream(method, url, headers=None, json=None):
        has_search = bool((json or {}).get("tools"))
        seen_calls.append((url, has_search))
        if has_search:
            return FakeAsyncStreamResponse(429, body="quota exceeded for google_search")
        if "gemini-3.5-flash-lite" in url:
            return FakeAsyncStreamResponse(200, lines=[_sse_chunk("Fallback ungrounded reply succeeded.", finish_reason="STOP")])
        return FakeAsyncStreamResponse(429, body="model quota exceeded")

    monkeypatch.setattr(orchestrator, "_get_httpx", lambda: make_fake_httpx(_stream))
    monkeypatch.setattr(orchestrator, "_fetch_catalog_context_with_sources", lambda *a, **kw: ("", []))
    req = orchestrator.ChatStreamRequest(
        conversationId="conv-ungrounded-fallback-1",
        messages=[orchestrator.ChatTurnInput(role="user", text="Do you know about the Marvel Doomsday movie?")],
        enableWebSearch=True,
    )
    joined = _run_stream_events(req)
    assert "Fallback ungrounded reply succeeded." in joined
    assert any(has_search for _, has_search in seen_calls)
    assert any(not has_search for _, has_search in seen_calls)
    assert orchestrator._GOOGLE_SEARCH_COOLDOWN_UNTIL > 0.0





