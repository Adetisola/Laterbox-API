"""Regression tests for the Laterbox full-platform audit remediation (Batch 1)."""

from __future__ import annotations

import asyncio
import base64
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError
from starlette.requests import Request

import api
import security
import updates
from ai import digest_transcribe, orchestrator, tts
from config import auth as config_auth
from config import models as config_models
from config import service as config_service
from gateway.adapters import GeminiRestAdapter
from gateway.models import GatewayRequestOptions, GatewayRuntimeConfig, TaskPriority, TaskRouteConfig
from gateway.service import ModelGateway
from watch_party import repository as wp_repo_mod
from watch_party.validation import WatchPartyError, hash_passcode
from tests.test_support import (
    make_ei_v3_repository,
    make_sqlite_client,
    make_test_client,
)


def _make_scope(
    *,
    path: str = "/health",
    headers: list[tuple[bytes, bytes]] | None = None,
    client_host: str = "10.0.0.1",
) -> dict:
    return {
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "scheme": "https",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": headers or [],
        "client": (client_host, 12345),
        "server": ("api.laterbox.xyz", 443),
    }


def test_c1_01_detail_path_and_stream_id_validation_and_hpp_safety(monkeypatch):
    assert api._validate_detail_path("good-movie-slug") == "good-movie-slug"
    assert api._validate_detail_path("movies/good-slug") == "movies/good-slug"
    assert api._validate_detail_path("slug&subjectId=999") is None
    assert api._validate_detail_path("slug?x=1") is None
    assert api._validate_detail_path("../etc/passwd") is None
    assert api._validate_stream_id("stream_123-abc") == "stream_123-abc"
    assert api._validate_stream_id("123&x=1") is None
    assert api._validated_stream_option("   ", api._validate_preferred_lang, "preferred_lang", empty_to_none=True) is None
    assert api._validated_stream_option("", api._validate_preferred_lang, "preferred_lang", empty_to_none=True) is None
    assert api._validated_stream_option("hi", api._validate_preferred_lang, "preferred_lang", empty_to_none=True) == "hi"

    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "0")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "0")
    monkeypatch.setattr(security, "get_api_key", lambda: "")
    monkeypatch.setattr(security, "get_firebase_project_number", lambda: "")
    client = make_test_client()

    bad_dp = client.get("/api/stream/12345?detail_path=foo%26subjectId%3D999")
    assert bad_dp.status_code == 400
    bad_sid = client.get("/api/stream/12345/captions?stream_id=1%26subjectId%3D9")
    assert bad_sid.status_code == 400


def test_c1_03_dub_fallback_does_not_promote_request_scoped_to_verified_dub(monkeypatch):
    eng = api.MovieBoxEngine.get_instance()
    eng.reset_session()
    try:
        monkeypatch.setattr(
            eng,
            "get_details",
            lambda sid: {
                "id": sid,
                "title": "Arrival",
                "duration_sec": 7000,
                "dubs": [{"subject_id": "dub_999", "lang_name": "Spanish"}],
            },
        )

        def fake_get_streams(sid, season=0, episode=0, detail_path=None, use_cache=True):
            if sid == "orig_123":
                return []
            return [
                {
                    "url": "https://cdn.example.com/dub.mp4",
                    "quality": "720p",
                    "quality_value": 720,
                    "verification_tier": "request_scoped",
                    "returned_subject_id": None,
                    "returned_title": "Totally Different Film",
                    "duration": 7000,
                }
            ]

        monkeypatch.setattr(eng, "get_streams", fake_get_streams)
        monkeypatch.setattr(eng, "get_playback_markers", lambda *a, **k: {})

        res = eng.resolve_streams_with_dub_fallback("orig_123", season=0, episode=0)
        assert res["streams"] == []
    finally:
        eng.reset_session()


def test_c1_09_reset_http_session_preserves_caches():
    eng = api.MovieBoxEngine.get_instance()
    eng.reset_session()
    try:
        eng._detail_cache["k1"] = (time.monotonic() + 300, {"title": "Cached"})
        eng._stream_cache[("s1", 0, 0)] = (time.monotonic() + 300, [{"url": "https://x.test/a.mp4"}])
        eng.reset_http_session()
        assert "k1" in eng._detail_cache
        assert ("s1", 0, 0) in eng._stream_cache
    finally:
        eng.reset_session()


def test_c1_10_web_service_body_cap_returns_413(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "0")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "0")
    client = make_test_client()
    oversized = b"x" * (1024 * 1024 + 128)
    resp = client.post(
        "/movies/metadata/runtimes",
        content=oversized,
        headers={
            "Content-Type": "application/json",
            "X-Laterbox-Web-Service": "v1=1.n.s",
        },
    )
    assert resp.status_code == 413


def test_c1_15_policy_url_allowlist_and_header_denylist():
    bad_edge = base64.b64encode(b"http://127.0.0.1:8080/internal").decode()
    assert api.extract_policy_resource(f"Edge-Cache-Cookie=urlprefix={bad_edge}") is None

    good_edge = base64.b64encode(b"https://cdn.example.com/hls/abc").decode()
    assert api.extract_policy_resource(f"Edge-Cache-Cookie=urlprefix={good_edge}") == "https://cdn.example.com/hls/abc/index.mpd"

    headers = api.MovieBoxEngine._build_stream_headers(
        "https://moviebox.ph",
        "https://cdn.example.com/video.mp4",
        sign_header_key="Authorization",
        sign_cookie="sig=1",
    )
    assert "Authorization" not in headers
    assert headers.get("Cookie") == "sig=1"


def test_c1_07_and_c2_03_trusted_client_ip_ignores_spoofed_headers(monkeypatch):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("LATERBOX_TRUSTED_PROXY_HOPS", raising=False)

    # Untrusted public peer: ignore all forwarding headers (use a real public IP, not RFC5737 TEST-NET which Python 3.12 marks is_private)
    req_untrusted = Request(
        _make_scope(
            headers=[
                (b"x-vercel-forwarded-for", b"1.1.1.1"),
                (b"x-forwarded-for", b"2.2.2.2"),
                (b"x-real-ip", b"3.3.3.3"),
            ],
            client_host="8.8.4.4",
        )
    )
    assert security.resolve_trusted_client_ip(req_untrusted) == "8.8.4.4"

    # Trusted proxy peer with default 1 hop: rightmost XFF wins, ignores spoofed leftmost XFF & X-Vercel-Forwarded-For
    req_proxied = Request(
        _make_scope(
            headers=[
                (b"x-vercel-forwarded-for", b"9.9.9.9"),
                (b"x-forwarded-for", b"spoofed.ip, 198.51.100.77"),
            ],
            client_host="172.18.0.5",
        )
    )
    assert security.resolve_trusted_client_ip(req_proxied) == "198.51.100.77"
    assert config_auth._client_ip(req_proxied) == "198.51.100.77"


def test_c1_17_cors_wraps_maintenance_503(monkeypatch):
    from config.models import MaintenanceConfig

    maint = MaintenanceConfig(enabled=True, mode="full", message="Down for maintenance")
    monkeypatch.setattr(config_service, "try_get_active_maintenance_nonblocking", lambda: (True, maint))
    client = make_test_client()
    resp = client.get("/search?q=test", headers={"Origin": "https://laterbox.xyz"})
    assert resp.status_code == 503
    assert resp.headers.get("access-control-allow-origin") == "https://laterbox.xyz"


def test_c1_04_c1_05_c1_11_c1_16_watch_party_hardening(tmp_path):
    now_holder = {"ms": 1_766_000_000_000}
    sql_client = make_sqlite_client(tmp_path=tmp_path, filename="wp.db")
    repo = wp_repo_mod.WatchPartyRepository(sql_client, now_ms_fn=lambda: now_holder["ms"])

    # C1-16: reject URL-injection characters in subject_id
    with pytest.raises(WatchPartyError) as exc_info:
        repo.validate_create_inputs(
            party_name="Bad",
            content_type="movie",
            provider_id="moviebox",
            subject_id="123&foo=bar",
            content_title="Test",
            now_ms=now_holder["ms"],
        )
    assert exc_info.value.code == "invalid_content"

    # Create passcode-protected room and test C1-05 concurrent rate limiting
    validated = repo.validate_create_inputs(
        party_name="Pass Room",
        content_type="episode",
        provider_id="moviebox",
        subject_id="ep_100",
        season_number=1,
        episode_number=1,
        content_title="Test Show",
        start_mode="now",
        passcode="7391",
        host_alias="Host",
        now_ms=now_holder["ms"],
    )
    room = repo.create_room(host_identity_key="host:1", validated=validated, backend_duration_ms=None, now_ms=now_holder["ms"])
    token = room.invite_token

    # Fire 12 concurrent wrong passcode attempts for same identity/ip -> max 8 invalid_passcode, rest 429 rate_limited
    results: list[int] = []
    lock = threading.Lock()

    def _attempt():
        try:
            repo.verify_room_passcode(
                invite_token=token,
                passcode="0000",
                caller_identity_key="guest:brute",
                client_ip="198.51.100.1",
            )
            status = 200
        except WatchPartyError as e:
            status = e.status_code
        with lock:
            results.append(status)

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(lambda _: _attempt(), range(12)))

    assert results.count(403) == 8
    assert results.count(429) == 4

    # C1-11: superseded session_id rejected with 409 on heartbeat
    j1 = repo.join_room(invite_token=token, caller_identity_key="guest:maya", client_ip="198.51.100.2", alias="Maya", passcode="7391")
    s1 = j1.my_participant.session_id
    j2 = repo.join_room(invite_token=token, caller_identity_key="guest:maya", client_ip="198.51.100.2", alias="Maya", passcode="7391")
    s2 = j2.my_participant.session_id
    assert s1 != s2
    with pytest.raises(WatchPartyError) as sup_exc:
        repo.heartbeat(invite_token=token, caller_identity_key="guest:maya", session_id=s1)
    assert sup_exc.value.status_code == 409
    assert sup_exc.value.code == "session_superseded"

    # C1-04: left participant + short duration cannot prematurely complete LIVE room
    now_holder["ms"] += 60_000 + 11 * 60_000  # 11 minutes live
    repo.heartbeat(invite_token=token, caller_identity_key="host:1", reported_duration_ms=180_000)
    live_after_1 = repo.heartbeat(invite_token=token, caller_identity_key="host:1", reported_duration_ms=180_000)
    assert live_after_1.state == "LIVE"
    assert live_after_1.duration_source == "fallback_default"

    # Maya reports 180s then leaves; must not poison calibration
    repo.heartbeat(invite_token=token, caller_identity_key="guest:maya", session_id=s2, reported_duration_ms=180_000)
    repo.leave_room(invite_token=token, caller_identity_key="guest:maya")
    still_live = repo.heartbeat(invite_token=token, caller_identity_key="host:1", reported_duration_ms=180_000)
    assert still_live.state == "LIVE"


def test_c2_01_c2_02_ai_isolation_and_validation(monkeypatch):
    # C2-01: action receipts scoped by caller identity
    orchestrator.record_action_result(
        orchestrator.ActionResultReport(
            conversationId="shared-conv",
            actionId="act1",
            actionType="DELETE_DOWNLOAD",
            status="executed",
            detail="user-a-secret-file",
        ),
        scope_key="user:a",
    )
    ctx_a = orchestrator.get_recent_action_context("shared-conv", scope_key="user:a")
    ctx_b = orchestrator.get_recent_action_context("shared-conv", scope_key="user:b")
    assert "user-a-secret-file" in ctx_a
    assert "user-a-secret-file" not in ctx_b

    # C2-02: digest cache keys scoped by caller identity
    req = digest_transcribe.DigestRequest(
        digestType="MORNING",
        entityKey="",
        stateHash="same-hash",
        locale="en",
        pendingCount=2,
        userName="Alice",
    )
    k_a = digest_transcribe._build_digest_cache_key(req, scope_key="user:a")
    k_b = digest_transcribe._build_digest_cache_key(req, scope_key="user:b")
    assert k_a != k_b

    # C2-05: invalid audio MIME rejected
    with pytest.raises(Exception) as mime_exc:
        asyncio.run(
            digest_transcribe.transcribe_speech_audio(
                digest_transcribe.TranscribeRequest(
                    audioBase64=base64.b64encode(b"hello-audio").decode(),
                    mimeType="image/svg+xml",
                ),
                rate_limit_key="user:a",
            )
        )
    assert "Unsupported audio MIME type" in str(mime_exc.value)

    # C2-16: unknown TTS MIME does not blindly wrap as PCM
    raw = b"not-audio-bytes"
    out_bytes, out_mime, _ = tts._normalize_to_wav(raw, "application/octet-stream", "hello", 1.0)
    assert out_bytes == raw
    assert out_mime != "audio/wav"

    # C2-15: model name validation rejects path traversal
    with pytest.raises(ValidationError):
        TaskRouteConfig(primaryModel="../evil", fallbackModels=[])
    with pytest.raises(ValidationError):
        TaskRouteConfig(primaryModel="gemini-2.5-flash", fallbackModels=["bad?q=1"])


def test_c2_07_gateway_loop_safe_primitives():
    adapter = GeminiRestAdapter()

    async def _get_client():
        return adapter._get_async_client(10.0)

    c1 = asyncio.run(_get_client())
    c2 = asyncio.run(_get_client())
    assert c1 is not c2

    gw = ModelGateway(policy_loader=lambda: GatewayRuntimeConfig(dailyTokenBudget=100))
    opts = GatewayRequestOptions(task="routine_extraction", priority=TaskPriority.USER_FACING, budgetReservationTokens=60)
    reserved = gw._reserve_budget(opts, gw.get_policy())
    assert reserved == 60
    with pytest.raises(Exception):
        gw._check_gate_and_budget(opts, gw.get_policy())
    gw._release_budget(reserved)
    gw._check_gate_and_budget(opts, gw.get_policy())


def test_c2_09_c2_10_c2_13_f04_f10_f12_contracts(monkeypatch, tmp_path):
    # C2-13: reset_config_cache(reset_quota_breaker=False) preserves tripped breaker
    from firestore_telemetry import (
        get_firestore_quota_retry_after,
        reset_firestore_quota_breaker,
        trip_firestore_quota_breaker,
    )

    reset_firestore_quota_breaker()
    trip_firestore_quota_breaker(repository="test", collection="test", cooldown_sec=60.0)
    config_service.reset_config_cache(reset_quota_breaker=False)
    assert get_firestore_quota_retry_after() > 0
    reset_firestore_quota_breaker()

    # F-04 & F-10: SeasonalCategoryRule accepts both months and startMonth/endMonth, new_episodes in AllowedRailId, 8 surfaces
    rule = config_models.SeasonalCategoryRule(
        id="holiday",
        label="Holiday",
        startMonth=12,
        endMonth=12,
        months=[12],
        keywords=["christmas"],
        boost=30.0,
    )
    assert rule.startMonth == 12
    assert rule.boost == 30.0
    ann = config_models.AnnouncementItem(
        id="a1",
        message="msg",
        surfaces=["home", "inbox", "movies", "profile", "collections", "downloads", "archive", "assistant"],
    )
    assert len(ann.surfaces) == 8
    cfg = config_models.ConfigPayload()
    assert "new_episodes" in config_models.ALLOWLISTED_RAIL_IDS

    # C2-09: playback_start with completed=True increments both playbackStarts and completions
    v3_repo = make_ei_v3_repository()
    from ei.v3_models import FeedbackEventV3

    v3_repo.ingest_feedback(
        "acct:1",
        [
            FeedbackEventV3(
                feedbackId="fb_0001",
                recommendationId="rec_0001",
                mediaKey="moviebox:1",
                action="playback_start",
                completed=True,
                createdAtMs=int(time.time() * 1000),
            )
        ],
    )
    m = v3_repo.get_evaluation_metrics("acct:1")
    assert m.playbackStarts == 1
    assert m.completions == 1

    # C2-10: delete_account_data clears _recent_events_cache entries
    v3_repo._recent_events_cache[("acct:1", 120)] = ([], time.monotonic() + 60)
    v3_repo.delete_account_data("acct:1")
    assert ("acct:1", 120) not in v3_repo._recent_events_cache


def test_f09_updates_debug_manifest_error_exposed(monkeypatch):
    monkeypatch.setattr(updates, "_github_request", lambda *a, **k: type("R", (), {"status_code": 200, "json": lambda self: {}, "headers": {}})())
    monkeypatch.setattr(updates, "_fetch_delta_manifest_for_asset", lambda *a, **k: (None, "boom"))
    payload = updates._normalize_release_payload(
        "Adetisola/Laterbox-Dist-Staging",
        {
            "id": 1,
            "tag_name": "debug-1001-abcdef1",
            "assets": [
                {"id": 11, "name": "debug-manifest.json", "size": 100},
            ],
        },
        channel="internal",
    )
    assert payload.get("debug_manifest_error") == "boom"


def test_e01_and_f12_analytics_range_and_sqlite_breaker(monkeypatch):
    from config import routes as config_routes
    from firestore_telemetry import (
        reset_firestore_quota_breaker,
        trip_firestore_quota_breaker,
    )
    from ei import routes as ei_routes
    from ei import v3_routes as ei_v3_routes
    from storage import sqlite_firestore as sq_mod

    assert config_routes._resolve_analytics_days(None, "7d") == 7
    assert config_routes._resolve_analytics_days(None, "14d") == 14
    assert config_routes._resolve_analytics_days(None, "90d") == 90
    assert config_routes._resolve_analytics_days(12, "7d") == 12
    assert config_routes._resolve_analytics_days(None, None) == 30

    # F-12: SQLite backend enabled ignores tripped Firestore quota breaker
    monkeypatch.setattr(sq_mod, "is_sqlite_backend_enabled", lambda: True)
    reset_firestore_quota_breaker()
    trip_firestore_quota_breaker(repository="test", collection="test", cooldown_sec=60.0)
    try:
        with ei_routes._translate_persistence_errors():
            pass
        with ei_v3_routes._translate_v3_persistence_errors():
            pass
    finally:
        reset_firestore_quota_breaker()


@pytest.mark.parametrize(
    ("guest_auth", "path", "error_status"),
    [
        ("true", "/home", None),
        ("true", "/non-allowlisted/admin-probe", 403),
        ("false", "/home", 401),
    ],
    ids=["allowlisted", "outside-allowlist", "guest-auth-disabled"],
)
def test_c1_06_user_token_respects_appcheck_and_route_allowlist(
    monkeypatch, guest_auth, path, error_status
):
    from fastapi import HTTPException
    from starlette.responses import Response

    assert "account" in security._GUEST_CATEGORY_LIMITS
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "true")
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "1234567890")
    monkeypatch.setattr(
        security,
        "verify_firebase_user_id_token",
        lambda token: {"uid": "user-123", "firebase": {"sign_in_provider": "google.com"}},
    )
    security.reset_guest_rate_limits()

    class _FakeRoute:
        def __init__(self, path: str) -> None:
            self.path = path

    scope = _make_scope(
        path=path,
        headers=[(b"x-laterbox-user-token", b"valid-user-jwt")],
        client_host="8.8.4.4",
    )
    scope["route"] = _FakeRoute(path)
    request = Request(scope)
    response = Response()
    monkeypatch.setenv("MOVIEBOX_ALLOW_GUEST_AUTH", guest_auth)
    if error_status is None:
        security.require_api_auth(request, response)
        assert request.state.auth_method == "firebase_account"
        assert response.headers["X-Laterbox-Auth-Path"] == "firebase_account"
    else:
        with pytest.raises(HTTPException) as exc:
            security.require_api_auth(request, response)
        assert exc.value.status_code == error_status
        assert exc.value.detail["code"] == "appcheck_required"


def test_pass7_leave_room_session_id_and_streaming_413_and_gateway_budget(tmp_path):
    from gateway.models import GatewayError

    # 1. P1 #3: leave_room rejects superseded session_id without evicting active session
    now_holder = {"ms": 1_766_000_000_000}
    sql_client = make_sqlite_client(tmp_path=tmp_path, filename="wp_leave.db")
    repo = wp_repo_mod.WatchPartyRepository(sql_client, now_ms_fn=lambda: now_holder["ms"])
    validated = repo.validate_create_inputs(
        party_name="Leave Guard",
        content_type="movie",
        provider_id="moviebox",
        subject_id="m_1",
        content_title="Test Movie",
        start_mode="now",
        host_alias="Host",
        now_ms=now_holder["ms"],
    )
    room = repo.create_room(host_identity_key="host:1", validated=validated, backend_duration_ms=None, now_ms=now_holder["ms"])
    token = room.invite_token
    j1 = repo.join_room(invite_token=token, caller_identity_key="guest:a", client_ip="198.51.100.3", alias="A")
    j2 = repo.join_room(invite_token=token, caller_identity_key="guest:a", client_ip="198.51.100.3", alias="A")
    old_sid = j1.my_participant.session_id
    new_sid = j2.my_participant.session_id
    assert old_sid != new_sid

    with pytest.raises(WatchPartyError) as sup_exc:
        repo.leave_room(invite_token=token, caller_identity_key="guest:a", session_id=old_sid)
    assert sup_exc.value.status_code == 409
    assert sup_exc.value.code == "session_superseded"
    state_after = repo.get_room_state(invite_token=token, caller_identity_key="guest:a")
    assert state_after.my_participant.presence != "left"

    left = repo.leave_room(invite_token=token, caller_identity_key="guest:a", session_id=new_sid)
    assert left.my_participant.presence == "left"

    # 2. P1 #4: chunked/streaming body > 1MB WITHOUT Content-Length returns 413 (not 500)
    chunk_size = 256 * 1024
    chunks = [b"x" * chunk_size for _ in range(5)]  # 1.25 MiB total
    sent_idx = 0
    captured_status = None
    captured_body = bytearray()

    async def _asgi_run():
        nonlocal sent_idx, captured_status
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "https",
            "path": "/api/inbox/resolve/twitter",
            "raw_path": b"/api/inbox/resolve/twitter",
            "query_string": b"",
            "headers": [
                (b"x-laterbox-web-service", b"v1=deadbeef"),
                (b"content-type", b"application/json"),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 443),
        }

        async def _recv():
            nonlocal sent_idx
            if sent_idx < len(chunks):
                body = chunks[sent_idx]
                sent_idx += 1
                return {"type": "http.request", "body": body, "more_body": sent_idx < len(chunks)}
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send(msg):
            nonlocal captured_status
            if msg["type"] == "http.response.start":
                captured_status = msg["status"]
            elif msg["type"] == "http.response.body":
                captured_body.extend(msg.get("body", b""))

        await api.app(scope, _recv, _send)

    asyncio.run(_asgi_run())
    assert captured_status == 413, f"Expected 413 for chunked oversized body, got {captured_status}: {captured_body!r}"

    # 3. P2 #11: ModelGateway._reserve_budget atomically rejects over-budget reservations
    gw = ModelGateway()
    policy = GatewayRuntimeConfig(dailyTokenBudget=100)
    opts = GatewayRequestOptions(
        task="assistant_reasoning",
        priority=TaskPriority.USER_FACING,
        budgetReservationTokens=60,
    )
    r1 = gw._reserve_budget(opts, policy)
    assert r1 == 60
    with pytest.raises(GatewayError):
        gw._reserve_budget(opts, policy)
    gw._release_budget(r1)
