"""Regression tests for Jan 2 PM autonomous engineering audit fixes."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import api
import metadata_enrichment
import security
from ai import orchestrator
from config import service as config_service
from ei.v3_models import FeedbackEventV3
from ei.v3_repository import EiV3Repository
from gateway.models import (
    DecisionQuestionNoul,
    GatewayError,
    GatewayErrorKind,
    GatewayRequestOptions,
    GatewayRuntimeConfig,
    TaskPriority,
    TaskRouteConfig,
)
from gateway.service import ModelGateway
from storage.sqlite_firestore import SqliteFirestoreClient


@pytest.mark.asyncio
async def test_grounded_chat_429_retries_same_model_ungrounded_without_poisoning_breakers(monkeypatch) -> None:
    """Grounded HTTP 429 must arm search cooldown and retry the same model ungrounded without opening circuit breakers."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret-key")
    monkeypatch.setattr(orchestrator, "_GOOGLE_SEARCH_COOLDOWN_UNTIL", 0.0)

    gw = ModelGateway()
    gw.get_policy = lambda: GatewayRuntimeConfig(
        globalPaused=False,
        taskRoutes={
            "assistant_reasoning": TaskRouteConfig(
                primaryModel="gemini-4-hydrogen",
                fallbackModels=["gemini-3.5-flash-lite"],
                timeoutSec=15.0,
            )
        },
    )
    monkeypatch.setattr("gateway.get_model_gateway", lambda: gw)

    calls: List[Dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, status_code: int, body: str = "", lines: List[str] | None = None):
            self.status_code = status_code
            self._body = body
            self._lines = lines or []
            self.headers = {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def aread(self) -> bytes:
            return self._body.encode("utf-8")

        async def aiter_lines(self):
            for ln in self._lines:
                yield ln

    class _FakeAsyncClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        def stream(self, method: str, url: str, headers=None, json=None):
            has_search = bool((json or {}).get("tools"))
            calls.append({"url": url, "has_search": has_search})
            if has_search:
                return _FakeResp(
                    429,
                    body='{"error":{"code":429,"message":"Quota exceeded for metric: google_search_grounding"}}',
                )
            sse_chunk = {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Hello from ungrounded fallback!"}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 8},
            }
            return _FakeResp(200, lines=[f"data: {json_mod.dumps(sse_chunk)}"])

    json_mod = json
    fake_httpx = MagicMock()
    fake_httpx.Timeout = lambda **kw: kw
    fake_httpx.AsyncClient = _FakeAsyncClient
    fake_httpx.TimeoutException = TimeoutError
    fake_httpx.HTTPError = RuntimeError
    monkeypatch.setattr(orchestrator, "_get_httpx", lambda: fake_httpx)

    req = orchestrator.ChatStreamRequest(
        conversationId="conv-1",
        messages=[orchestrator.ChatTurnInput(role="user", text="What movies came out this week?")],
        enableWebSearch=True,
    )
    events = [ev async for ev in orchestrator.stream_chat_events(req)]
    joined = "".join(events)

    assert "Hello from ungrounded fallback!" in joined
    assert "event: response_complete" in joined
    assert "event: response_error" not in joined
    # First call tried primary with web_search=True, second retried SAME primary with web_search=False
    assert len(calls) == 2
    assert "gemini-4-hydrogen" in calls[0]["url"] and calls[0]["has_search"] is True
    assert "gemini-4-hydrogen" in calls[1]["url"] and calls[1]["has_search"] is False
    # Zero model circuit breakers opened, and search cooldown is armed
    assert gw._is_circuit_open("gemini-4-hydrogen") is False
    assert gw._is_circuit_open("gemini-3.5-flash-lite") is False
    assert orchestrator._GOOGLE_SEARCH_COOLDOWN_UNTIL > time.monotonic()


def test_stream_endpoint_sanitizes_preferred_lang_and_detail_path_while_rejecting_injections(monkeypatch) -> None:
    """/api/stream/{id} must accept benign client audio labels & upstream slugs while rejecting unsafe chars with 400."""
    monkeypatch.setenv("LATERBOX_AUTH_MODE", "off")
    app = api.app
    eng = api._get_engine()

    captured: List[Dict[str, Any]] = []

    def _fake_resolve(subject_id: str, **kwargs):
        captured.append({"subject_id": subject_id, **kwargs})
        return {
            "streams": [{"url": "https://cdn.example/video.mp4", "quality": "720p"}],
            "markers": {},
            "source_count": 1,
        }

    monkeypatch.setattr(eng, "resolve_streams_with_dub_fallback", _fake_resolve)
    client = TestClient(app)

    # Benign Android track labels with middle-dot, parens, accents, slash -> 200 with sanitized language
    r1 = client.get("/api/stream/orig_100", params={"preferred_lang": "English · 2ch"})
    assert r1.status_code == 200
    assert captured[-1].get("preferred_lang") == "English"

    r2 = client.get("/api/stream/orig_100", params={"preferred_lang": "Español (Dub)"})
    assert r2.status_code == 200
    assert captured[-1].get("preferred_lang") == "Espanol"

    r3 = client.get("/api/stream/orig_100", params={"preferred_lang": "Original Audio"})
    assert r3.status_code == 200
    assert "preferred_lang" not in captured[-1]

    # Benign upstream detail_path with spaces/apostrophe/unicode degrades to None instead of 400
    r4 = client.get("/api/stream/orig_100", params={"detail_path": "l'été marvel+2026"})
    assert r4.status_code == 200
    assert captured[-1].get("detail_path") is None

    # Injection / path traversal still strictly rejected with HTTP 400
    r_bad_lang = client.get("/api/stream/orig_100", params={"preferred_lang": "hi;drop"})
    assert r_bad_lang.status_code == 400
    r_bad_path = client.get("/api/stream/orig_100", params={"detail_path": "../etc/passwd"})
    assert r_bad_path.status_code == 400


@pytest.mark.asyncio
async def test_gateway_decide_and_embed_enforce_wall_clock_deadline() -> None:
    """decide() and embed_text() must honor enforceWallClockDeadline and cap per-attempt timeouts."""
    gw = ModelGateway()
    gw.get_policy = lambda: GatewayRuntimeConfig(
        globalPaused=False,
        maxRetriesPerModel=2,
        taskRoutes={
            "decision_validation": TaskRouteConfig(primaryModel="gemini-decision-1", timeoutSec=3.0),
            "semantic_embedding": TaskRouteConfig(primaryModel="gemini-embedding-001", timeoutSec=3.0),
        },
    )

    seen_timeouts: List[float] = []

    class _SlowAdapter:
        def is_configured(self) -> bool:
            return True

        async def decide(self, *, model: str, payload: Dict[str, Any], timeout_sec: float):
            seen_timeouts.append(timeout_sec)
            raise GatewayError(GatewayErrorKind.TIMEOUT, "timed out", retryable=True, model=model)

        async def embed_content(self, *, model: str, payload: Dict[str, Any], timeout_sec: float):
            seen_timeouts.append(timeout_sec)
            raise GatewayError(GatewayErrorKind.TIMEOUT, "timed out", retryable=True, model=model)

    gw._adapters["google_gemini"] = _SlowAdapter()

    with pytest.raises(GatewayError):
        await gw.decide(
            options=GatewayRequestOptions(
                task="decision_validation",
                priority=TaskPriority.USER_UNDERSTANDING,
                enforceWallClockDeadline=True,
            ),
            shared_input="ctx",
            questions={"q1": DecisionQuestionNoul(instructions="Safe?")},
        )

    with pytest.raises(GatewayError):
        await gw.embed_text(
            options=GatewayRequestOptions(
                task="semantic_embedding",
                priority=TaskPriority.USER_UNDERSTANDING,
                enforceWallClockDeadline=True,
            ),
            text="thriller movies",
        )

    assert len(seen_timeouts) >= 2
    assert all(t <= 3.0 for t in seen_timeouts)


def test_ei_v3_rollup_updates_are_transactional_under_concurrency(tmp_path) -> None:
    """Concurrent record_aggregate_quality_rollup & record_daily_reaction_rollup writes must not lose counts."""
    db_path = tmp_path / "ei_rollups.sqlite3"
    client = SqliteFirestoreClient(str(db_path))
    repo = EiV3Repository(db_override=client)

    def _worker(i: int) -> None:
        ev = FeedbackEventV3(
            feedbackId=f"ev_{i:04d}",
            recommendationId=f"rec_{i:04d}",
            mediaKey=f"m_{i}",
            action="impression",
            createdAtMs=1798875000000 + i,
        )
        repo.record_aggregate_quality_rollup(f"scope_{i % 5}", [ev])
        repo.record_daily_reaction_rollup(f"scope_{i % 5}", action="explicit_like", now_ms=1798875000000)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(24)))

    agg_snap = repo._global_meta_doc(client, "aggregate_quality").get()
    assert agg_snap.exists
    agg = agg_snap.to_dict()
    assert agg["impressions"] == 24
    assert agg["activeScopesSampled"] == 5

    day = repo._utc_day_key(1798875000000)
    daily_snap = repo._daily_stats_col(client).document(day).get()
    assert daily_snap.exists
    daily = daily_snap.to_dict()
    assert daily["titleLikes"] == 24
    assert daily["scopesWithReactions"] == 5


@pytest.mark.asyncio
async def test_config_sse_stream_exits_promptly_when_client_disconnects(monkeypatch) -> None:
    """stream_published_config_events must exit immediately once is_disconnected() returns True."""
    fake_rec = MagicMock(revision=42, publishedAt="2027-01-02T00:00:00Z", etag='"rev-42"')
    monkeypatch.setattr(config_service, "get_published_cached", lambda **_kw: (fake_rec, "hit"))

    checks = {"n": 0}

    async def _is_disconnected() -> bool:
        checks["n"] += 1
        return checks["n"] >= 1

    gen = config_service.stream_published_config_events(
        last_known_revision=42,
        max_duration_sec=30.0,
        poll_interval_sec=0.1,
        is_disconnected=_is_disconnected,
    )
    started = time.monotonic()
    chunks = [chunk async for chunk in gen]
    elapsed = time.monotonic() - started

    assert len(chunks) == 1
    assert "event: config_version" in chunks[0]
    assert elapsed < 2.0


def test_resolve_tmdb_origin_metadata_disambiguates_homonyms(monkeypatch) -> None:
    """resolve_tmdb_origin_metadata must match exact year when provided and refuse ambiguous homonyms without year."""
    monkeypatch.setenv("TMDB_API_KEY", "test-tmdb-key")
    metadata_enrichment._origin_cache.clear()

    detail_calls: List[int] = []

    class _FakeResp:
        def __init__(self, payload: Dict[str, Any]):
            self.status_code = 200
            self._payload = payload
            self.content = json.dumps(payload).encode("utf-8")

        def json(self):
            return self._payload

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def get(self, url: str, headers=None, params=None):
            if "/search/movie" in url:
                return _FakeResp(
                    {
                        "results": [
                            {"id": 101, "title": "The Gift", "release_date": "2000-12-22"},
                            {"id": 202, "title": "The Gift", "release_date": "2015-08-07"},
                        ]
                    }
                )
            if "/movie/202" in url:
                detail_calls.append(202)
                return _FakeResp(
                    {
                        "id": 202,
                        "original_language": "en",
                        "origin_country": ["US"],
                        "production_countries": [{"iso_3166_1": "US"}],
                        "external_ids": {"imdb_id": "tt4178092"},
                    }
                )
            raise AssertionError(f"Unexpected URL: {url}")

    # Without release_year, two exact-title homonyms must NOT guess the wrong 2000 film
    ambiguous = metadata_enrichment.resolve_tmdb_origin_metadata(
        title="The Gift",
        kind="movie",
        http_client_factory=_FakeClient,
    )
    assert ambiguous == {}
    assert detail_calls == []

    # With release_year=2015, resolves the exact 2015 entry (id=202)
    matched = metadata_enrichment.resolve_tmdb_origin_metadata(
        title="The Gift",
        kind="movie",
        release_year=2015,
        http_client_factory=_FakeClient,
    )
    assert str(matched.get("tmdb_id")) == "202"
    assert matched.get("imdb_id") == "tt4178092"
    assert detail_calls == [202]
