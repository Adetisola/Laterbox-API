"""Focused regression tests for PR #14 Round 3 review fixes."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List
from unittest.mock import patch

import pytest
from fastapi import HTTPException

import api
import security
from ai import orchestrator as ai_orch
from ai import titles as ai_titles
from ai.orchestrator import ChatStreamRequest, ChatTurnInput
from analytics import geo as analytics_geo
from analytics.repository import _build_watch_retention_response
from ei.v3_models import CatalogRecordV3
from ei.v3_repository import EiPersistenceError, EiV3Repository, _safe_doc_id
from gateway.adapters import classify_http_error
from gateway.models import GatewayErrorKind, GatewayRuntimeConfig
from gateway.service import ModelGateway
from status_monitoring.repository import FirestoreStatusRepository
from status_monitoring import routes as status_routes


# ---------------------------------------------------------------------------
# 1 & 2: ei/v3_repository.py staged upsert rollback + ID-keyed get_all
# ---------------------------------------------------------------------------


class _FakeRef:
    def __init__(self, doc_id: str, parent: Any = None):
        self.id = doc_id
        self._parent = parent

    def collection(self, name: str):
        return _FakeCol(name, parent=self)

    def get(self):
        return _FakeSnap(self, False, None)


class _FakeCol:
    def __init__(self, name: str, parent: Any = None):
        self.name = name
        self._parent = parent

    def document(self, doc_id: str):
        return _FakeRef(doc_id, parent=self)

    def stream(self):
        return []


class _FakeSnap:
    def __init__(self, ref: _FakeRef, exists: bool, data: Dict[str, Any] | None):
        self.reference = ref
        self.id = ref.id
        self.exists = exists
        self._data = data

    def to_dict(self):
        return self._data


class _QuotaFailBatch:
    def set(self, ref, data, merge=False):
        pass

    def delete(self, ref):
        pass

    def commit(self):
        raise RuntimeError("429 Quota exceeded RESOURCE_EXHAUSTED")


class _FakeDbQuotaFail:
    def collection(self, name: str):
        return _FakeCol(name)

    def get_all(self, refs):
        return [_FakeSnap(r, False, None) for r in refs]

    def batch(self):
        return _QuotaFailBatch()


def test_upsert_catalog_records_does_not_mutate_memory_on_firestore_failure_and_counts_quota():
    repo = EiV3Repository(db_override=_FakeDbQuotaFail())
    rec = CatalogRecordV3(
        canonicalId="imdb:tt9999001",
        mediaKey="moviebox:9999001",
        providerId="moviebox",
        titleId="9999001",
        imdbId="tt9999001",
        tmdbId="9999001",
        title="Atomic Rollback Test",
        releaseYear=2025,
        contentType="movie",
    )
    # Seed point record cache to ensure it isn't cleared on failed commit either
    with repo._lock:
        repo._cache_point_record_locked("imdb:tt9999001", rec.model_copy(update={"title": "Cached Old"}))

    with pytest.raises(EiPersistenceError):
        repo.upsert_catalog_records([rec])

    assert repo._fs_quota_errors >= 1
    assert "imdb:tt9999001" not in repo._canonical_ids_set
    assert "imdb:tt9999001" not in repo._ext_id_to_canonical
    assert "moviebox:9999001" not in repo._provider_to_canonical
    assert all("imdb:tt9999001" not in s.records for s in repo._catalog_shards.values())
    assert "imdb:tt9999001" in repo._point_record_cache


def test_resolve_catalog_records_batch_and_manifest_load_use_id_keyed_lookup():
    rec_a = CatalogRecordV3(
        canonicalId="imdb:tt0000001",
        mediaKey="moviebox:1",
        providerId="moviebox",
        titleId="1",
        title="Alpha",
    )
    rec_b = CatalogRecordV3(
        canonicalId="imdb:tt0000002",
        mediaKey="moviebox:2",
        providerId="moviebox",
        titleId="2",
        title="Beta",
    )

    class _ReversedGetAllDb:
        def collection(self, name: str):
            return _FakeCol(name)

        def get_all(self, refs):
            snaps = []
            for r in reversed(list(refs)):
                if r.id == _safe_doc_id("imdb:tt0000001"):
                    snaps.append(_FakeSnap(r, True, rec_a.model_dump(mode="json")))
                elif r.id == _safe_doc_id("imdb:tt0000002"):
                    snaps.append(_FakeSnap(r, True, rec_b.model_dump(mode="json")))
                elif r.id.startswith("shard_"):
                    snaps.append(
                        _FakeSnap(
                            r,
                            True,
                            {"shardId": r.id, "canonicalIds": [f"cid_{r.id}"], "records": {}},
                        )
                    )
                else:
                    snaps.append(_FakeSnap(r, False, None))
            return snaps

    repo = EiV3Repository(db_override=_ReversedGetAllDb())
    manifests = repo._load_catalog_manifests_readonly()
    assert manifests["shard_00"].canonicalIds == ["cid_shard_00"]
    assert manifests["shard_07"].canonicalIds == ["cid_shard_07"]

    shards = repo._load_catalog_shards()
    assert shards["shard_00"].shardId == "shard_00"
    assert shards["shard_07"].shardId == "shard_07"

    repo.invalidate_catalog_cache()
    resolved = repo.resolve_catalog_records_batch(["imdb:tt0000001", "imdb:tt0000002"])
    assert resolved["imdb:tt0000001"].title == "Alpha"
    assert resolved["imdb:tt0000002"].title == "Beta"


# ---------------------------------------------------------------------------
# 3: status_monitoring read failures return None and avoid corrupting state
# ---------------------------------------------------------------------------


def test_status_repository_returns_none_on_read_failure_and_route_skips_alert_overwrite():
    class _FailingMetaDb:
        def collection(self, name: str):
            class _Col:
                def document(self, doc_id: str):
                    class _Doc:
                        def get(self, timeout=None):
                            raise RuntimeError("Firestore unavailable")
                    return _Doc()
            return _Col()

    repo = FirestoreStatusRepository(prefix="testlb", db_override=_FailingMetaDb())
    assert repo.get_alerted_outage_ids(bypass_cache=True) is None
    assert repo.get_failure_streaks(bypass_cache=True) is None

    # Route aborts cleanly with 503 when failure streaks cannot be read (never resets active streaks to 0)
    class _StubRepo:
        def try_acquire_refresh_lock(self, force=False):
            return (True, None)

        def release_refresh_lock(self):
            self.released = True

        def get_previous_statuses(self, bypass_cache=True):
            return {"core_api": "degraded"}

        def get_failure_streaks(self, bypass_cache=True):
            return None

    stub = _StubRepo()
    with patch.object(status_routes, "get_status_repository", return_value=stub):
        with pytest.raises(HTTPException) as exc_info:
            status_routes._execute_locked_refresh(range_key="24h", force=True)
    assert exc_info.value.status_code == 503
    assert getattr(stub, "released", False) is True


# ---------------------------------------------------------------------------
# 4 & 6: gateway cooldown preservation, 4096-byte error body, orchestrator
# ---------------------------------------------------------------------------


def test_classify_http_error_inspects_past_char_240_for_rpm_quota_id():
    padding = "x" * 300
    body = f'{{"error": {{"message": "{padding}", "details": [{{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel"}}]}}}}'
    err = classify_http_error(429, body, model="gemini-2.5-flash")
    assert err.kind == GatewayErrorKind.RATE_LIMITED
    assert err.retryable is True


def test_gateway_transient_error_never_shortens_longer_quota_cooldown():
    gw = ModelGateway()
    gw.get_policy = lambda: GatewayRuntimeConfig(circuitFailureThreshold=2, circuitCooldownSec=30.0)
    now = time.monotonic()
    gw._model_open_until["gemini-2.5-flash"] = now + 600.0
    gw._model_failures["gemini-2.5-flash"] = 1
    gw.record_external_call(
        task="assistant_reasoning",
        model="gemini-2.5-flash",
        latency_ms=50,
        error_kind=GatewayErrorKind.SERVER_ERROR,
    )
    assert gw._model_open_until["gemini-2.5-flash"] >= now + 590.0


def test_orchestrator_all_circuits_open_emits_cooldown_without_phantom_server_error():
    recorded: List[Dict[str, Any]] = []

    class _FakeGw:
        _project_quota_open_until = 0.0

        def get_policy(self):
            return GatewayRuntimeConfig(disabledModels=[])

        def _is_circuit_open(self, model: str) -> bool:
            return True

        def record_external_call(self, **kwargs):
            recorded.append(kwargs)

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, *args, **kwargs):
            raise AssertionError("Should never stream when all models are circuit-open")

    class _FakeHttpx:
        Timeout = lambda *a, **kw: None
        AsyncClient = _FakeAsyncClient
        TimeoutException = TimeoutError
        HTTPError = RuntimeError

    req = ChatStreamRequest(
        conversationId="conv_test_open",
        messages=[ChatTurnInput(role="user", text="Recommend a thriller")],
    )

    async def _run():
        events = []
        with patch("gateway.get_model_gateway", return_value=_FakeGw()), \
             patch.object(ai_orch, "_get_httpx", return_value=_FakeHttpx()), \
             patch.object(ai_titles, "get_gemini_api_key", return_value="test-key"), \
             patch.object(ai_orch, "get_gemini_chat_model_candidates", return_value=["m1", "m2"]):
            async for ev in ai_orch.stream_chat_events(req):
                events.append(ev)
        return events

    out = "".join(asyncio.run(_run()))
    assert recorded == []
    assert '"MODEL_COOLDOWN"' in out
    assert '"retryable": true' in out.lower()


def test_orchestrator_grounded_all_quota_exhausted_skips_ungrounded_and_records_once():
    recorded: List[Dict[str, Any]] = []
    stream_calls: List[bool] = []

    class _FakeResp:
        status_code = 429
        headers = {"retry-after": "45"}

        async def aread(self):
            return b'{"error": {"message": "Exceeded your current quota per_day"}}'

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method, url, headers=None, json=None):
            stream_calls.append(bool(json and json.get("tools")))
            return _FakeResp()

    class _FakeHttpx:
        Timeout = lambda *a, **kw: None
        AsyncClient = _FakeAsyncClient
        TimeoutException = TimeoutError
        HTTPError = RuntimeError

    class _FakeGw:
        _project_quota_open_until = 0.0

        def get_policy(self):
            return GatewayRuntimeConfig(disabledModels=[])

        def _is_circuit_open(self, model: str) -> bool:
            return False

        def record_external_call(self, **kwargs):
            recorded.append(kwargs)

    req = ChatStreamRequest(
        conversationId="conv_test_quota",
        messages=[ChatTurnInput(role="user", text="Who won Best Picture in 2026?")],
    )

    async def _run():
        events = []
        with patch("gateway.get_model_gateway", return_value=_FakeGw()), \
             patch.object(ai_orch, "_get_httpx", return_value=_FakeHttpx()), \
             patch.object(ai_titles, "get_gemini_api_key", return_value="test-key"), \
             patch.object(ai_orch, "get_gemini_chat_model_candidates", return_value=["m_only"]):
            async for ev in ai_orch.stream_chat_events(req):
                events.append(ev)
        return events

    out = "".join(asyncio.run(_run()))
    # Only the grounded call happened; ungrounded pass was skipped
    assert stream_calls == [True]
    # Recorded exactly once (no double record)
    assert len(recorded) == 1
    assert recorded[0]["error_kind"] == GatewayErrorKind.QUOTA_EXHAUSTED
    # Emits QUOTA_EXHAUSTED with retryable=False and retryAfterSeconds=45
    assert '"code": "QUOTA_EXHAUSTED"' in out
    assert '"retryable": false' in out
    assert '"retryAfterSeconds": 45' in out


# ---------------------------------------------------------------------------
# 5: analytics/geo.py strict env gating & no client_ip fallthrough
# ---------------------------------------------------------------------------


def test_geo_explicit_client_ip_never_falls_through_to_raw_xff():
    ip = analytics_geo._extract_public_client_ip(
        {"x-forwarded-for": "102.89.45.10", "x-real-ip": "102.89.45.10"},
        client_ip="127.0.0.1",
        peer_ip="127.0.0.1",
    )
    assert ip is None


# ---------------------------------------------------------------------------
# 7: api.py passes expected_client=sess to reset_http_session
# ---------------------------------------------------------------------------


def test_api_request_passes_expected_client_to_reset_http_session():
    client = api.MovieBoxEngine()
    fake_sess = object()
    captured = {}

    def _fake_reset(expected_client=None, force=False):
        captured["expected_client"] = expected_client
        return True

    def _boom(*args, **kwargs):
        raise RuntimeError("boom")

    with patch.object(type(client), "session", property(lambda self: fake_sess)), \
         patch.object(client, "_http_get", side_effect=_boom), \
         patch.object(client, "reset_http_session", side_effect=_fake_reset):
        with pytest.raises(HTTPException):
            client.api_request("GET", "/test", use_token=False)
    assert captured["expected_client"] is fake_sess


# ---------------------------------------------------------------------------
# 8: analytics explicit fallback_success returns count; legacy returns None
# ---------------------------------------------------------------------------


def test_analytics_explicit_fallback_events_return_concrete_success_count():
    from datetime import datetime, timezone

    now_ms = int(time.time() * 1000)
    today = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc).date().isoformat()
    wr = _build_watch_retention_response(
        days=7,
        now_ms=now_ms,
        storage_backend="memory",
        qualified_days_rows=[],
        cohort_rows=[],
        funnel_rows=[],
        qos_rows=[
            {"localDay": today, "metricName": "fallback_attempt", "count": 2, "sumMs": 0, "buckets": {}},
            {"localDay": today, "metricName": "fallback_success", "count": 1, "sumMs": 0, "buckets": {}},
        ],
        ei_rows=[],
    )
    assert wr["playbackQuality"]["fallbackAttempts"] == 2
    assert wr["playbackQuality"]["fallbackSuccesses"] == 1

    wr_legacy = _build_watch_retention_response(
        days=7,
        now_ms=now_ms,
        storage_backend="memory",
        qualified_days_rows=[],
        cohort_rows=[],
        funnel_rows=[],
        qos_rows=[
            {"localDay": today, "metricName": "stream_fallback_switch_count", "count": 1, "sumMs": 3, "buckets": {}},
        ],
        ei_rows=[],
    )
    assert wr_legacy["playbackQuality"]["fallbackAttempts"] == 3
    assert wr_legacy["playbackQuality"]["fallbackSuccesses"] is None


# ---------------------------------------------------------------------------
# 9: share subject_id validation aligns with shared-title.ts
# ---------------------------------------------------------------------------


def test_validate_share_subject_id_allows_canonical_and_rejects_traversal():
    assert security.validate_share_subject_id("imdb:tt0816692") == "imdb:tt0816692"
    assert security.validate_share_subject_id("tmdb.157336:movie-1") == "tmdb.157336:movie-1"
    with pytest.raises(HTTPException) as exc1:
        security.validate_share_subject_id("foo..bar")
    assert exc1.value.status_code == 400
    with pytest.raises(HTTPException) as exc2:
        security.validate_share_subject_id("bad/id")
    assert exc2.value.status_code == 400


# ---------------------------------------------------------------------------
# Round 4 PR #14 fixes: orchestrator pass state + watch party room_ended code
# ---------------------------------------------------------------------------


def test_orchestrator_pass1_open_circuits_no_double_record_and_no_search_cooldown():
    recorded: List[Dict[str, Any]] = []
    open_models: set[str] = set()
    calls: List[tuple[str, bool]] = []

    class _FakeResp:
        def __init__(self, status_code: int, body: bytes):
            self.status_code = status_code
            self.headers: Dict[str, str] = {}
            self._body = body

        async def aread(self):
            return self._body

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method, url, headers=None, json=None):
            model = url.split("/")[-1].split(":")[0]
            has_tools = bool(json and json.get("tools"))
            calls.append((model, has_tools))
            if model == "m1":
                # Transient RPM 429 on m1 advances to m2 (and we simulate circuit opening afterward)
                open_models.add("m1")
                return _FakeResp(429, b'{"error": {"message": "Rate limit per minute"}}')
            # Final model m2 hits hard daily QUOTA_EXHAUSTED, opening its circuit
            open_models.add("m2")
            return _FakeResp(429, b'{"error": {"message": "Exceeded your current quota per_day"}}')

    class _FakeHttpx:
        Timeout = lambda *a, **kw: None
        AsyncClient = _FakeAsyncClient
        TimeoutException = TimeoutError
        HTTPError = RuntimeError

    class _FakeGw:
        _project_quota_open_until = 0.0

        def get_policy(self):
            return GatewayRuntimeConfig(disabledModels=[])

        def _is_circuit_open(self, model: str) -> bool:
            return model in open_models

        def record_external_call(self, **kwargs):
            recorded.append(kwargs)

    req = ChatStreamRequest(
        conversationId="conv_round4_pass1",
        messages=[ChatTurnInput(role="user", text="Who won Best Picture in 2026?")],
    )

    prev_cooldown = ai_orch._GOOGLE_SEARCH_COOLDOWN_UNTIL
    ai_orch._GOOGLE_SEARCH_COOLDOWN_UNTIL = 0.0
    try:
        async def _run():
            events = []
            with patch("gateway.get_model_gateway", return_value=_FakeGw()), \
                 patch.object(ai_orch, "_get_httpx", return_value=_FakeHttpx()), \
                 patch.object(ai_titles, "get_gemini_api_key", return_value="test-key"), \
                 patch.object(ai_orch, "get_gemini_chat_model_candidates", return_value=["m1", "m2"]):
                async for ev in ai_orch.stream_chat_events(req):
                    events.append(ev)
            return events

        out = "".join(asyncio.run(_run()))
        # Grounding cooldown must NOT be set when last error is QUOTA_EXHAUSTED
        assert ai_orch._GOOGLE_SEARCH_COOLDOWN_UNTIL == 0.0
    finally:
        ai_orch._GOOGLE_SEARCH_COOLDOWN_UNTIL = prev_cooldown

    assert calls == [("m1", True), ("m2", True)]
    # Grounded RPM 429 on m1 is intentionally not recorded as a circuit failure;
    # m2's QUOTA_EXHAUSTED is recorded exactly once (never double-recorded when Pass 1 skips open circuits)!
    assert [r["model"] for r in recorded] == ["m2"]
    assert [r["error_kind"] for r in recorded] == [GatewayErrorKind.QUOTA_EXHAUSTED]
    assert '"code": "QUOTA_EXHAUSTED"' in out


def test_orchestrator_same_model_400_retry_does_not_inflate_pass_attempted():
    recorded: List[Dict[str, Any]] = []
    calls: List[tuple[bool, bool]] = []

    class _FakeResp:
        def __init__(self, status_code: int, body: bytes):
            self.status_code = status_code
            self.headers: Dict[str, str] = {}
            self._body = body

        async def aread(self):
            return self._body

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method, url, headers=None, json=None):
            has_tools = bool(json and json.get("tools"))
            has_thinking = bool(json and (json.get("generationConfig") or {}).get("thinkingConfig"))
            calls.append((has_tools, has_thinking))
            if has_thinking:
                return _FakeResp(400, b'{"error": {"message": "thinkingConfig unsupported"}}')
            return _FakeResp(429, b'{"error": {"message": "Exceeded your current quota per_day"}}')

    class _FakeHttpx:
        Timeout = lambda *a, **kw: None
        AsyncClient = _FakeAsyncClient
        TimeoutException = TimeoutError
        HTTPError = RuntimeError

    class _FakeGw:
        _project_quota_open_until = 0.0

        def get_policy(self):
            return GatewayRuntimeConfig(disabledModels=[])

        def _is_circuit_open(self, model: str) -> bool:
            return False

        def record_external_call(self, **kwargs):
            recorded.append(kwargs)

    req = ChatStreamRequest(
        conversationId="conv_round4_retry",
        messages=[ChatTurnInput(role="user", text="Who won Best Picture in 2026?")],
    )

    prev_cooldown = ai_orch._GOOGLE_SEARCH_COOLDOWN_UNTIL
    ai_orch._GOOGLE_SEARCH_COOLDOWN_UNTIL = 0.0
    try:
        async def _run():
            events = []
            with patch("gateway.get_model_gateway", return_value=_FakeGw()), \
                 patch.object(ai_orch, "_get_httpx", return_value=_FakeHttpx()), \
                 patch.object(ai_titles, "get_gemini_api_key", return_value="test-key"), \
                 patch.object(ai_orch, "get_gemini_chat_model_candidates", return_value=["m_only"]):
                async for ev in ai_orch.stream_chat_events(req):
                    events.append(ev)
            return events

        out = "".join(asyncio.run(_run()))
        assert ai_orch._GOOGLE_SEARCH_COOLDOWN_UNTIL == 0.0
    finally:
        ai_orch._GOOGLE_SEARCH_COOLDOWN_UNTIL = prev_cooldown

    # First call fails 400 (thinkingConfig), same-model retry fails 429 QUOTA_EXHAUSTED;
    # distinct attempted model count is 1 so ungrounded pass is skipped!
    assert len(calls) == 2
    assert all(has_tools for has_tools, _ in calls)
    assert len(recorded) == 1
    assert recorded[0]["error_kind"] == GatewayErrorKind.QUOTA_EXHAUSTED
    assert '"code": "QUOTA_EXHAUSTED"' in out


def test_watch_party_initial_non_live_room_ended_event_includes_code():
    from watch_party import routes as wp_routes

    class _FakeRepo:
        def check_reaction_stream_access(self, **kwargs):
            return ("room_ended", "ENDED", 10, 1700000000000)

        def register_reaction_waiter(self, *args, **kwargs):
            pass

        def unregister_reaction_waiter(self, *args, **kwargs):
            pass

    class _FakeRequest:
        headers: Dict[str, str] = {}

        async def is_disconnected(self):
            return False

    async def _run():
        with patch.object(wp_routes, "get_watch_party_repository", return_value=_FakeRepo()), \
             patch.object(wp_routes, "_resolve_caller_identity_key", return_value="u1"):
            resp = await wp_routes.stream_watch_party_reactions(
                invite_token="tok_ended",
                request=_FakeRequest(),
                after_id=None,
                session_id="sess_1",
            )
            chunks = []
            async for chunk in resp.body_iterator:
                chunks.append(chunk if isinstance(chunk, str) else chunk.decode("utf-8"))
            return "".join(chunks)

    body = asyncio.run(_run())
    assert "event: room_ended" in body
    ended_lines = [line for line in body.splitlines() if line.startswith("data: ")]
    ended_json = json.loads(ended_lines[-1][len("data: "):])
    assert ended_json["room_state"] == "ENDED"
    assert ended_json["code"] == "ENDED"
    assert ended_json["server_time_ms"] == 1700000000000


def test_orchestrator_project_quota_open_emits_retry_after_and_clears_timeout():
    import time as _t

    class _FakeHttpx:
        class TimeoutException(Exception):
            pass

        class HTTPError(Exception):
            pass

        class Timeout:
            def __init__(self, *args, **kwargs):
                pass

        class AsyncClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def stream(self, *args, **kwargs):
                raise AssertionError("Should short-circuit on project quota cooldown")

    class _FakeGw:
        _project_quota_open_until = _t.monotonic() + 75.0

        def get_policy(self):
            return GatewayRuntimeConfig(disabledModels=[])

        def _is_circuit_open(self, model: str) -> bool:
            return False

        def record_external_call(self, **kwargs):
            raise AssertionError("Should not record external call when project quota is open")

    req = ChatStreamRequest(
        conversationId="conv_proj_quota_ra",
        messages=[ChatTurnInput(role="user", text="Hi")],
    )

    async def _run():
        events = []
        with patch("gateway.get_model_gateway", return_value=_FakeGw()), \
             patch.object(ai_orch, "_get_httpx", return_value=_FakeHttpx()), \
             patch.object(ai_titles, "get_gemini_api_key", return_value="test-key"), \
             patch.object(ai_orch, "get_gemini_chat_model_candidates", return_value=["m1", "m2"]):
            async for ev in ai_orch.stream_chat_events(req):
                events.append(ev)
        return "".join(events)

    out = asyncio.run(_run())
    assert '"code": "QUOTA_EXHAUSTED"' in out
    assert '"retryable": false' in out
    data_lines = [line for line in out.splitlines() if line.startswith("data: ")]
    payload = json.loads(data_lines[-1][len("data: "):])
    assert payload["retryAfterSeconds"] >= 60


def test_orchestrator_grounded_http_error_does_not_leak_stale_timeout():

    recorded = []
    open_circuits: set[str] = set()

    class _FakeTimeout(Exception):
        pass

    class _FakeHttpErr(Exception):
        pass

    class _FakeHttpx:
        TimeoutException = _FakeTimeout
        HTTPError = _FakeHttpErr

        class Timeout:
            def __init__(self, *args, **kwargs):
                pass

        class AsyncClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def stream(self, method, url, **kwargs):
                if "m1" in url:
                    open_circuits.add("m1")
                    raise _FakeTimeout("m1 timed out")
                open_circuits.add("m2")
                raise _FakeHttpErr("m2 transport drop")

    class _FakeGw:
        _project_quota_open_until = 0.0

        def get_policy(self):
            return GatewayRuntimeConfig(disabledModels=[])

        def _is_circuit_open(self, model: str) -> bool:
            return model in open_circuits

        def record_external_call(self, **kwargs):
            recorded.append(kwargs)

    req = ChatStreamRequest(
        conversationId="conv_grounded_httperr",
        messages=[ChatTurnInput(role="user", text="Who won Best Picture in 2026?")],
    )

    prev_cooldown = ai_orch._GOOGLE_SEARCH_COOLDOWN_UNTIL
    ai_orch._GOOGLE_SEARCH_COOLDOWN_UNTIL = 0.0
    try:
        async def _run():
            events = []
            with patch("gateway.get_model_gateway", return_value=_FakeGw()), \
                 patch.object(ai_orch, "_get_httpx", return_value=_FakeHttpx()), \
                 patch.object(ai_titles, "get_gemini_api_key", return_value="test-key"), \
                 patch.object(ai_orch, "get_gemini_chat_model_candidates", return_value=["m1", "m2"]):
                async for ev in ai_orch.stream_chat_events(req):
                    events.append(ev)
            return "".join(events)

        out = asyncio.run(_run())
    finally:
        ai_orch._GOOGLE_SEARCH_COOLDOWN_UNTIL = prev_cooldown

    assert [r["error_kind"] for r in recorded] == [GatewayErrorKind.TIMEOUT, GatewayErrorKind.CONNECTION_ERROR]
    assert '"code": "UPSTREAM_ERROR"' in out
    assert '"code": "TIMEOUT"' not in out
