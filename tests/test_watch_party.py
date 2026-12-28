"""Comprehensive tests for Laterbox Watch Party V1 backend."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

import api
import security
from storage.sqlite_firestore import SqliteFirestoreClient
from watch_party import routes as watch_party_routes
from watch_party.repository import (
    FALLBACK_EPISODE_DURATION_MS,
    FALLBACK_MOVIE_DURATION_MS,
    IMMEDIATE_LEAD_SECONDS,
    MAX_SCHEDULE_AHEAD_MS,
    WatchPartyRepository,
    set_watch_party_repository_for_testing,
)
from watch_party.validation import (
    WatchPartyError,
    count_graphemes,
    hash_passcode,
    normalize_alias,
    validate_alias,
    validate_invite_token,
    validate_party_name,
    validate_passcode,
    verify_passcode,
)

BASE_NOW_MS = 1_766_620_000_000


class _FakeClock:
    def __init__(self, start_ms: int = BASE_NOW_MS) -> None:
        self._lock = threading.Lock()
        self.now_ms = int(start_ms)

    def __call__(self) -> int:
        with self._lock:
            return self.now_ms

    def advance(self, delta_ms: int) -> int:
        with self._lock:
            self.now_ms += int(delta_ms)
            return self.now_ms


@pytest.fixture()
def wp_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = str(tmp_path / "watch_party.db")
    db = SqliteFirestoreClient(db_path)
    clock = _FakeClock(BASE_NOW_MS)
    repo = WatchPartyRepository(client=db, now_ms_fn=clock, immediate_lead_seconds=60, stale_presence_ms=45_000)
    set_watch_party_repository_for_testing(repo)
    security.reset_guest_rate_limits()
    security._clear_verified_id_token_cache_for_tests()
    monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
    monkeypatch.delenv("MOVIEBOX_REQUIRE_APPCHECK", raising=False)
    monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
    monkeypatch.delenv("FIREBASE_PROJECT_NUMBER", raising=False)
    monkeypatch.delenv("LATERBOX_SHARE_METADATA_KEY", raising=False)
    monkeypatch.setattr(watch_party_routes, "_runtime_lookup_fn", None)

    client = TestClient(api.app)
    try:
        yield {"db": db, "clock": clock, "repo": repo, "client": client}
    finally:
        set_watch_party_repository_for_testing(None)
        db.close()


def _create_payload(**overrides: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "party_name": "Friday Sci-Fi Night",
        "content_type": "movie",
        "provider_id": "moviebox",
        "subject_id": "998877",
        "content_title": "Interstellar",
        "poster_url": "https://pbcdnw.aoneroom.com/posters/interstellar.jpg",
        "backdrop_url": "https://pbcdnw.aoneroom.com/backdrops/interstellar.jpg",
        "release_year": "2014",
        "canonical_duration_ms": 10_140_000,
        "start_mode": "now",
    }
    base.update(overrides)
    return base


def _headers(install_id: str) -> Dict[str, str]:
    return {"X-Laterbox-Install-Id": install_id}


def _assert_no_secrets_leaked(payload: Dict[str, Any], raw_passcode: str | None = None) -> None:
    text = str(payload)
    assert "room_id" not in payload
    assert "passcode_hash" not in payload
    assert "passcode_hash" not in text
    assert "host_identity_key" not in payload
    assert "stream_url" not in text
    assert "streams" not in payload
    if raw_passcode:
        assert raw_passcode not in text
        assert raw_passcode not in payload.get("invite_url", "")


# ---------------------------------------------------------------------------
# 1. Unicode grapheme counting & party name / alias / passcode validation
# ---------------------------------------------------------------------------

def test_grapheme_counting_and_validation_rules(wp_env):
    assert count_graphemes("") == 0
    assert count_graphemes("abc") == 3
    assert count_graphemes("e\u0301") == 1
    assert count_graphemes("e\u0301\u0327") == 1
    assert count_graphemes("🎬") == 1
    assert count_graphemes("👍🏽") == 1
    assert count_graphemes("❤️") == 1
    assert count_graphemes("👨‍👩‍👧‍👦") == 1
    assert count_graphemes("🇺🇸") == 1
    assert count_graphemes("🇺🇸🇬🇧") == 2
    assert count_graphemes("🇺🇸U") == 2
    assert count_graphemes("👩🏽‍🚀") == 1
    assert count_graphemes("🏳️‍🌈") == 1

    # Trim & valid boundaries
    assert validate_party_name("  abc  ") == "abc"
    assert validate_party_name("a" * 50) == "a" * 50
    assert validate_party_name("🎬👨‍👩‍👧‍👦🇺🇸") == "🎬👨‍👩‍👧‍👦🇺🇸"  # 3 graphemes
    assert validate_party_name("e\u0301" * 50) == "e\u0301" * 50
    assert validate_party_name("🎬" * 50) == "🎬" * 50

    for bad in (None, "", "   \t  ", "ab", "🎬🇺🇸", "a" * 51, "abc\nline", "abc\x00def", "abc\u202edef"):
        with pytest.raises(WatchPartyError) as exc_info:
            validate_party_name(bad)
        assert exc_info.value.code == "invalid_party_name"

    # Alias validation
    assert validate_alias(None) is None
    assert validate_alias("") is None
    assert validate_alias("   ") is None
    assert validate_alias("  Maya 👨‍👩‍👧‍👦  ") == "Maya 👨‍👩‍👧‍👦"
    assert validate_alias("🎬" * 24) == "🎬" * 24
    with pytest.raises(WatchPartyError) as exc_info:
        validate_alias("🎬" * 25)
    assert exc_info.value.code == "invalid_alias"
    with pytest.raises(WatchPartyError) as exc_info:
        validate_alias("Bad\nName")
    assert exc_info.value.code == "invalid_alias"

    # Normalization: NFKC + whitespace collapse + casefold
    assert normalize_alias("  𝐀lice   Smith ") == normalize_alias("alice smith")
    assert normalize_alias("Café") == normalize_alias("café")

    # Invite token format
    assert validate_invite_token("aB3_dE6-gH9_jK2-mN5p") is True
    assert validate_invite_token("short") is False
    assert validate_invite_token("a" * 65) is False
    assert validate_invite_token("bad$token_with_symbols_123") is False

    # Passcode validation & scrypt hashing
    assert validate_passcode(None) is None
    assert validate_passcode("") is None
    assert validate_passcode("  1234  ") == "1234"
    for bad_pc in ("   ", "123", "x" * 33, "ab\ncd"):
        with pytest.raises(WatchPartyError) as exc_info:
            validate_passcode(bad_pc)
        assert exc_info.value.code == "invalid_passcode_format"

    hashed = hash_passcode("secret-99")
    assert hashed.startswith("scrypt$16384$8$1$")
    assert "secret-99" not in hashed
    assert verify_passcode("secret-99", hashed) is True
    assert verify_passcode("wrong-99", hashed) is False
    assert verify_passcode("secret-99", "not-a-valid-hash") is False


def test_party_name_validation_via_api(wp_env):
    client = wp_env["client"]
    # Missing party_name
    res = client.post("/watch-party/v1/rooms", json=_create_payload(party_name=None), headers=_headers("inst_host_1"))
    assert res.status_code == 400
    assert res.json()["detail"]["code"] == "invalid_party_name"

    # Too short (2 chars)
    res = client.post("/watch-party/v1/rooms", json=_create_payload(party_name="Hi"), headers=_headers("inst_host_1"))
    assert res.status_code == 400
    assert res.json()["detail"]["code"] == "invalid_party_name"

    # Whitespace-only
    res = client.post("/watch-party/v1/rooms", json=_create_payload(party_name="     "), headers=_headers("inst_host_1"))
    assert res.status_code == 400
    assert res.json()["detail"]["code"] == "invalid_party_name"

    # 51 graphemes
    res = client.post("/watch-party/v1/rooms", json=_create_payload(party_name="a" * 51), headers=_headers("inst_host_1"))
    assert res.status_code == 400
    assert res.json()["detail"]["code"] == "invalid_party_name"

    # 3 grapheme Unicode/ZWJ/flag succeeds and trims
    res = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(party_name="  🎬👨‍👩‍👧‍👦🇺🇸  "),
        headers=_headers("inst_host_1"),
    )
    assert res.status_code == 201
    assert res.json()["party_name"] == "🎬👨‍👩‍👧‍👦🇺🇸"


# ---------------------------------------------------------------------------
# 2. Scheduling, host cancel rules, and runtime lookup
# ---------------------------------------------------------------------------

def test_scheduling_and_cancel_rules(wp_env):
    client = wp_env["client"]
    clock = wp_env["clock"]

    # Immediate mode gets 60s lead-in
    now_res = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(start_mode="now"),
        headers=_headers("inst_sched_host"),
    )
    assert now_res.status_code == 201
    now_room = now_res.json()
    assert now_room["state"] == "SCHEDULED"
    assert now_room["scheduled_start_at_ms"] == BASE_NOW_MS + IMMEDIATE_LEAD_SECONDS * 1000
    assert now_room["target_position_ms"] == 0
    assert now_room["invite_url"] == f"https://laterbox.xyz/party/{now_room['invite_token']}"
    _assert_no_secrets_leaked(now_room)

    # Past scheduled rejected
    past_res = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(start_mode="scheduled", scheduled_start_at_ms=BASE_NOW_MS - 30_000),
        headers=_headers("inst_sched_host"),
    )
    assert past_res.status_code == 400
    assert past_res.json()["detail"]["code"] == "invalid_schedule"

    # >30 days ahead rejected
    far_res = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(start_mode="scheduled", scheduled_start_at_ms=BASE_NOW_MS + MAX_SCHEDULE_AHEAD_MS + 1_000),
        headers=_headers("inst_sched_host"),
    )
    assert far_res.status_code == 400
    assert far_res.json()["detail"]["code"] == "invalid_schedule"

    # Valid future schedule (distinct host identity under 1-active-hosted-party rule)
    future_start = BASE_NOW_MS + 2 * 60 * 60 * 1000
    fut_res = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(start_mode="scheduled", scheduled_start_at_ms=future_start),
        headers=_headers("inst_sched_host_2"),
    )
    assert fut_res.status_code == 201
    fut_token = fut_res.json()["invite_token"]

    # Join guest to future room
    join_res = client.post(
        f"/watch-party/v1/rooms/{fut_token}/join",
        json={"alias": "GuestOne"},
        headers=_headers("inst_sched_guest"),
    )
    assert join_res.status_code == 200

    # Non-host cannot cancel
    non_host_cancel = client.post(f"/watch-party/v1/rooms/{fut_token}/cancel", headers=_headers("inst_sched_guest"))
    assert non_host_cancel.status_code == 403
    assert non_host_cancel.json()["detail"]["code"] == "not_host"

    # Host cancels before start
    cancel_res = client.post(f"/watch-party/v1/rooms/{fut_token}/cancel", headers=_headers("inst_sched_host_2"))
    assert cancel_res.status_code == 200
    assert cancel_res.json()["state"] == "CANCELLED"

    # Joining cancelled room rejected
    late_join = client.post(
        f"/watch-party/v1/rooms/{fut_token}/join",
        json={"alias": "LateUser"},
        headers=_headers("inst_sched_late"),
    )
    assert late_join.status_code == 409
    assert late_join.json()["detail"]["code"] == "room_cancelled"

    # Advance clock past now_room's lead-in -> LIVE; host can cancel a live party
    clock.advance(60_000)
    state_res = client.get(f"/watch-party/v1/rooms/{now_room['invite_token']}/state", headers=_headers("inst_sched_host"))
    assert state_res.status_code == 200
    assert state_res.json()["state"] == "LIVE"
    assert state_res.json()["playback_started_at_ms"] == now_room["scheduled_start_at_ms"]

    # Non-host cannot cancel a live room
    guest_join = client.post(
        f"/watch-party/v1/rooms/{now_room['invite_token']}/join",
        json={"alias": "ViewerLive"},
        headers=_headers("inst_sched_live_guest"),
    )
    assert guest_join.status_code == 200
    non_host_cancel = client.post(
        f"/watch-party/v1/rooms/{now_room['invite_token']}/cancel",
        headers=_headers("inst_sched_live_guest"),
    )
    assert non_host_cancel.status_code == 403
    assert non_host_cancel.json()["detail"]["code"] == "not_host"

    # Host cancels the live room -> CANCELLED, and connected guest sees CANCELLED on next heartbeat
    live_cancel = client.post(f"/watch-party/v1/rooms/{now_room['invite_token']}/cancel", headers=_headers("inst_sched_host"))
    assert live_cancel.status_code == 200
    assert live_cancel.json()["state"] == "CANCELLED"
    assert live_cancel.json()["completed_at_ms"] is not None

    guest_hb = client.post(
        f"/watch-party/v1/rooms/{now_room['invite_token']}/heartbeat",
        json={"session_id": guest_join.json()["my_participant"]["session_id"]},
        headers=_headers("inst_sched_live_guest"),
    )
    assert guest_hb.status_code == 200
    assert guest_hb.json()["state"] == "CANCELLED"

    # Cancelling an already-cancelled room returns 409 room_cancelled
    second_cancel = client.post(f"/watch-party/v1/rooms/{now_room['invite_token']}/cancel", headers=_headers("inst_sched_host"))
    assert second_cancel.status_code == 409
    assert second_cancel.json()["detail"]["code"] == "room_cancelled"


def test_runtime_lookup_before_transaction_and_fallbacks(wp_env, monkeypatch: pytest.MonkeyPatch):
    client = wp_env["client"]
    called_ids: List[str] = []

    def _lookup(subject_id: str):
        called_ids.append(subject_id)
        if subject_id == "boom_id":
            raise RuntimeError("upstream down")
        return {"duration_sec": 7200}

    monkeypatch.setattr(watch_party_routes, "_runtime_lookup_fn", _lookup)

    # moviebox movie uses backend canonical duration
    r1 = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(provider_id="moviebox", subject_id="mv_100", canonical_duration_ms=None),
        headers=_headers("inst_rt_host_1"),
    )
    assert r1.status_code == 201
    assert r1.json()["duration_ms"] == 7_200_000
    assert r1.json()["duration_source"] == "canonical"
    assert called_ids == ["mv_100"]

    # Lookup failure falls back cleanly to client canonical_duration_ms
    r2 = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(provider_id="canonical", subject_id="boom_id", canonical_duration_ms=5_400_000),
        headers=_headers("inst_rt_host_2"),
    )
    assert r2.status_code == 201
    assert r2.json()["duration_ms"] == 5_400_000
    assert r2.json()["duration_source"] == "client_canonical"
    assert called_ids == ["mv_100", "boom_id"]

    # Non-moviebox/canonical skips lookup and falls back to default when missing
    r3 = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(provider_id="ia", subject_id="ia_999", canonical_duration_ms=None),
        headers=_headers("inst_rt_host_3"),
    )
    assert r3.status_code == 201
    assert r3.json()["duration_ms"] == FALLBACK_MOVIE_DURATION_MS
    assert r3.json()["duration_source"] == "fallback_default"
    assert called_ids == ["mv_100", "boom_id"]

    # Episode fallback duration
    r4 = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(
            content_type="episode",
            provider_id="tmdb",
            subject_id="tv_42",
            season_number=1,
            episode_number=3,
            episode_title="Pilot",
            canonical_duration_ms=None,
        ),
        headers=_headers("inst_rt_host_4"),
    )
    assert r4.status_code == 201
    assert r4.json()["duration_ms"] == FALLBACK_EPISODE_DURATION_MS
    assert r4.json()["duration_source"] == "fallback_default"


# ---------------------------------------------------------------------------
# 3. Passcode protection, hiding participants, and rate limits
# ---------------------------------------------------------------------------

def test_passcode_protection_and_rate_limiting(wp_env):
    client = wp_env["client"]
    db = wp_env["db"]

    create = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(passcode="Dune2026!", host_alias="Paul"),
        headers=_headers("inst_pc_host"),
    )
    assert create.status_code == 201
    room = create.json()
    token = room["invite_token"]
    assert room["requires_passcode"] is True
    _assert_no_secrets_leaked(room, raw_passcode="Dune2026!")

    # DB stores scrypt hash, never plaintext
    stored = db.execute_sql("SELECT passcode_hash FROM lb_watch_party_rooms WHERE invite_token = ?", (token,))[0][0]
    assert stored.startswith("scrypt$16384$8$1$")
    assert "Dune2026!" not in stored

    # Preview by unauthorized caller hides participant list
    preview = client.get(f"/watch-party/v1/rooms/{token}", headers=_headers("inst_pc_stranger"))
    assert preview.status_code == 200
    preview_body = preview.json()
    assert preview_body["requires_passcode"] is True
    assert preview_body["participants"] == []
    assert preview_body["my_participant"] is None
    assert preview_body["active_participant_count"] == 1
    _assert_no_secrets_leaked(preview_body, raw_passcode="Dune2026!")

    # Missing passcode -> 401 passcode_required
    missing = client.post(f"/watch-party/v1/rooms/{token}/join", json={"alias": "Chani"}, headers=_headers("inst_pc_guest"))
    assert missing.status_code == 401
    assert missing.json()["detail"]["code"] == "passcode_required"

    # Wrong passcode -> 403 invalid_passcode with generic message
    wrong = client.post(
        f"/watch-party/v1/rooms/{token}/join",
        json={"alias": "Chani", "passcode": "wrong123"},
        headers=_headers("inst_pc_guest"),
    )
    assert wrong.status_code == 403
    assert wrong.json()["detail"]["code"] == "invalid_passcode"
    assert wrong.json()["detail"]["message"] == "Incorrect passcode. Please try again."

    # Verify-passcode endpoint accepts correct passcode
    ok_verify = client.post(
        f"/watch-party/v1/rooms/{token}/verify-passcode",
        json={"passcode": "Dune2026!"},
        headers=_headers("inst_pc_guest"),
    )
    assert ok_verify.status_code == 200
    assert ok_verify.json() == {"valid": True}

    # Join with correct passcode reveals participants
    joined = client.post(
        f"/watch-party/v1/rooms/{token}/join",
        json={"alias": "Chani", "passcode": "Dune2026!"},
        headers=_headers("inst_pc_guest"),
    )
    assert joined.status_code == 200
    assert len(joined.json()["participants"]) == 2
    assert joined.json()["is_member"] is True

    # Rate limit after 8 wrong attempts per (identity_key, invite_token)
    for attempt in range(8):
        r = client.post(
            f"/watch-party/v1/rooms/{token}/verify-passcode",
            json={"passcode": f"bad-{attempt}"},
            headers=_headers("inst_pc_brute"),
        )
        assert r.status_code == 403
        assert r.json()["detail"]["code"] == "invalid_passcode"

    blocked = client.post(
        f"/watch-party/v1/rooms/{token}/verify-passcode",
        json={"passcode": "Dune2026!"},
        headers=_headers("inst_pc_brute"),
    )
    assert blocked.status_code == 429
    assert blocked.json()["detail"]["code"] == "rate_limited"
    assert "retry-after" in {k.lower() for k in blocked.headers}

    # Open room preview shows participant list
    open_room = client.post("/watch-party/v1/rooms", json=_create_payload(host_alias="HostOpen"), headers=_headers("inst_open_host")).json()
    open_prev = client.get(f"/watch-party/v1/rooms/{open_room['invite_token']}", headers=_headers("inst_open_viewer"))
    assert open_prev.status_code == 200
    assert len(open_prev.json()["participants"]) == 1

    # Room creation rate limit: max 10 / 5 min per identity_key (cancel each before next so 1-active-host rule passes)
    for i in range(10):
        cr = client.post("/watch-party/v1/rooms", json=_create_payload(party_name=f"Spam Room {i}"), headers=_headers("inst_creator_spam"))
        assert cr.status_code == 201
        cancel_res = client.post(
            f"/watch-party/v1/rooms/{cr.json()['invite_token']}/cancel",
            headers=_headers("inst_creator_spam"),
        )
        assert cancel_res.status_code == 200
    cr_blocked = client.post("/watch-party/v1/rooms", json=_create_payload(party_name="Spam Room 10"), headers=_headers("inst_creator_spam"))
    assert cr_blocked.status_code == 429
    assert cr_blocked.json()["detail"]["code"] == "rate_limited"


# ---------------------------------------------------------------------------
# 4. Alias allocation, NFKC collisions, leave/rejoin, and cross-device dedup
# ---------------------------------------------------------------------------

def test_alias_allocation_collision_leave_rejoin_and_dedup(wp_env):
    client = wp_env["client"]

    # Creator without alias gets "Anonymous"
    created = client.post("/watch-party/v1/rooms", json=_create_payload(host_alias=None), headers=_headers("inst_al_host"))
    assert created.status_code == 201
    token = created.json()["invite_token"]
    assert created.json()["my_participant"]["display_alias"] == "Anonymous"
    assert created.json()["my_participant"]["is_anonymous"] is True

    # Creator passing Android client field name "alias" sets host display alias
    created_alias = client.post(
        "/watch-party/v1/rooms",
        json={**_create_payload(host_alias=None), "alias": "TimiHost"},
        headers=_headers("inst_al_host_alias"),
    )
    assert created_alias.status_code == 201
    assert created_alias.json()["my_participant"]["display_alias"] == "TimiHost"
    assert created_alias.json()["host_alias"] == "TimiHost"

    # Guest explicitly claims "Anonymous 2"
    g_exp = client.post(f"/watch-party/v1/rooms/{token}/join", json={"alias": "Anonymous 2"}, headers=_headers("inst_al_g2"))
    assert g_exp.status_code == 200
    assert g_exp.json()["my_participant"]["display_alias"] == "Anonymous 2"
    assert g_exp.json()["my_participant"]["is_anonymous"] is False

    # Anonymous guest skips "Anonymous" and "Anonymous 2" -> gets "Anonymous 3"
    g_anon = client.post(f"/watch-party/v1/rooms/{token}/join", json={}, headers=_headers("inst_al_g3"))
    assert g_anon.status_code == 200
    assert g_anon.json()["my_participant"]["display_alias"] == "Anonymous 3"
    assert g_anon.json()["my_participant"]["is_anonymous"] is True

    # Explicit alias collision with case/NFKC/whitespace folding
    g_maya = client.post(f"/watch-party/v1/rooms/{token}/join", json={"alias": "Maya  Lin"}, headers=_headers("inst_al_maya"))
    assert g_maya.status_code == 200
    collision = client.post(f"/watch-party/v1/rooms/{token}/join", json={"alias": "  𝐦aya lin "}, headers=_headers("inst_al_impostor"))
    assert collision.status_code == 409
    assert collision.json()["detail"]["code"] == "alias_taken"

    # Explicit leave removes from active count but preserves alias on rejoin
    left = client.post(f"/watch-party/v1/rooms/{token}/leave", headers=_headers("inst_al_maya"))
    assert left.status_code == 200
    assert left.json()["my_participant"]["presence"] == "left"
    assert left.json()["active_participant_count"] == 3
    assert left.json()["is_member"] is False
    assert left.json()["can_rejoin"] is True

    # State/heartbeat rejected while left
    st_left = client.get(f"/watch-party/v1/rooms/{token}/state", headers=_headers("inst_al_maya"))
    assert st_left.status_code == 403
    assert st_left.json()["detail"]["code"] == "not_member"

    # Another user still cannot steal Maya's alias while she is left
    steal = client.post(f"/watch-party/v1/rooms/{token}/join", json={"alias": "maya lin"}, headers=_headers("inst_al_thief"))
    assert steal.status_code == 409
    assert steal.json()["detail"]["code"] == "alias_taken"

    # Maya rejoins smoothly with same alias and rotated session_id
    old_session = g_maya.json()["my_participant"]["session_id"]
    rejoined = client.post(f"/watch-party/v1/rooms/{token}/join", json={"alias": "DifferentName"}, headers=_headers("inst_al_maya"))
    assert rejoined.status_code == 200
    assert rejoined.json()["my_participant"]["display_alias"] == "Maya  Lin"
    assert rejoined.json()["my_participant"]["session_id"] != old_session
    assert rejoined.json()["active_participant_count"] == 4

    # Cross-device same-account dedup
    repo = wp_env["repo"]
    validated = repo.validate_create_inputs(**_create_payload(host_alias="Alex"), now_ms=BASE_NOW_MS)
    acct_room = repo.create_room(host_identity_key="account:uid_alex", validated=validated, now_ms=BASE_NOW_MS)
    rejoin_same_acct = repo.join_room(
        invite_token=acct_room.invite_token,
        caller_identity_key="account:uid_alex",
        client_ip="10.0.0.2",
        alias="AlexPhone2",
    )
    assert rejoin_same_acct.active_participant_count == 1
    assert len(rejoin_same_acct.participants) == 1
    assert rejoin_same_acct.my_participant is not None
    assert rejoin_same_acct.my_participant.display_alias == "Alex"


# ---------------------------------------------------------------------------
# 5. True concurrency proof via ThreadPoolExecutor(max_workers=16)
# ---------------------------------------------------------------------------

def test_concurrent_explicit_alias_and_anonymous_joins(wp_env):
    repo: WatchPartyRepository = wp_env["repo"]
    db: SqliteFirestoreClient = wp_env["db"]

    validated = repo.validate_create_inputs(**_create_payload(host_alias="HostUser"), now_ms=BASE_NOW_MS)
    room = repo.create_room(host_identity_key="install:host_conc", validated=validated, now_ms=BASE_NOW_MS)

    # 16 concurrent joins racing for the exact same explicit alias
    barrier1 = threading.Barrier(16)

    def _race_explicit(idx: int):
        barrier1.wait()
        try:
            res = repo.join_room(
                invite_token=room.invite_token,
                caller_identity_key=f"install:exp_{idx}",
                client_ip=f"10.0.1.{idx}",
                alias="Cinephile",
            )
            return ("ok", res.my_participant.display_alias if res.my_participant else None)
        except WatchPartyError as exc:
            return (exc.status_code, exc.code)

    with ThreadPoolExecutor(max_workers=16) as pool:
        exp_results = list(pool.map(_race_explicit, range(16)))

    oks = [r for r in exp_results if r[0] == "ok"]
    conflicts = [r for r in exp_results if r == (409, "alias_taken")]
    assert len(oks) == 1
    assert len(conflicts) == 15

    # 16 concurrent anonymous joins in a fresh room (with explicit host alias so anon starts at "Anonymous")
    room2 = repo.create_room(host_identity_key="install:host_conc_2", validated=validated, now_ms=BASE_NOW_MS)
    barrier2 = threading.Barrier(16)

    def _race_anon(idx: int):
        barrier2.wait()
        res = repo.join_room(
            invite_token=room2.invite_token,
            caller_identity_key=f"install:anon_{idx}",
            client_ip=f"10.0.2.{idx}",
            alias=None,
        )
        assert res.my_participant is not None
        return res.my_participant.display_alias

    with ThreadPoolExecutor(max_workers=16) as pool:
        anon_aliases = list(pool.map(_race_anon, range(16)))

    expected = {"Anonymous"} | {f"Anonymous {n}" for n in range(2, 17)}
    assert set(anon_aliases) == expected
    assert len(anon_aliases) == 16

    rows = db.execute_sql(
        "SELECT normalized_alias FROM lb_watch_party_participants WHERE room_id = (SELECT room_id FROM lb_watch_party_rooms WHERE invite_token = ?)",
        (room2.invite_token,),
    )
    norm_list = [r[0] for r in rows]
    assert len(norm_list) == len(set(norm_list)) == 17


# ---------------------------------------------------------------------------
# 6. Lifecycle, runtime calibration, and TTL pruning
# ---------------------------------------------------------------------------

def test_lifecycle_host_disconnect_and_duration_calibration(wp_env):
    client = wp_env["client"]
    clock = wp_env["clock"]
    db = wp_env["db"]

    # Create movie room without canonical runtime -> fallback_default (180 min)
    created = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(provider_id="ia", subject_id="ia_calib", canonical_duration_ms=None, host_alias="Host"),
        headers=_headers("inst_cal_host"),
    )
    assert created.status_code == 201
    token = created.json()["invite_token"]
    assert created.json()["duration_source"] == "fallback_default"
    assert created.json()["duration_ms"] == FALLBACK_MOVIE_DURATION_MS

    # Guest joins
    g1 = client.post(f"/watch-party/v1/rooms/{token}/join", json={"alias": "G1"}, headers=_headers("inst_cal_g1"))
    assert g1.status_code == 200

    # Advance 60s -> LIVE; host leaves/disconnects and NEVER heartbeats again
    clock.advance(60_000)
    client.post(f"/watch-party/v1/rooms/{token}/leave", headers=_headers("inst_cal_host"))

    # Guest reports single premature end-of-stream -> must NOT terminate room
    hb1 = client.post(
        f"/watch-party/v1/rooms/{token}/heartbeat",
        json={"reported_duration_ms": 5_400_000, "client_ended": True},
        headers=_headers("inst_cal_g1"),
    )
    assert hb1.status_code == 200
    assert hb1.json()["state"] == "LIVE"
    assert hb1.json()["duration_source"] == "fallback_default"

    # Disagreeing second client (> ±5%) does NOT lock calibration
    g2 = client.post(f"/watch-party/v1/rooms/{token}/join", json={"alias": "G2"}, headers=_headers("inst_cal_g2"))
    assert g2.status_code == 200
    hb_disagree = client.post(
        f"/watch-party/v1/rooms/{token}/heartbeat",
        json={"reported_duration_ms": 7_200_000},
        headers=_headers("inst_cal_g2"),
    )
    assert hb_disagree.status_code == 200
    assert hb_disagree.json()["duration_source"] == "fallback_default"

    # Agreeing update locks median duration (5_400_000 and 5_500_000 -> median 5_450_000)
    hb_agree = client.post(
        f"/watch-party/v1/rooms/{token}/heartbeat",
        json={"reported_duration_ms": 5_500_000},
        headers=_headers("inst_cal_g2"),
    )
    assert hb_agree.status_code == 200
    assert hb_agree.json()["duration_source"] == "calibrated"
    assert hb_agree.json()["duration_ms"] == 5_450_000

    # Advance to completion -> COMPLETED even without host
    clock.advance(5_450_000)
    st_done = client.get(f"/watch-party/v1/rooms/{token}/state", headers=_headers("inst_cal_g1"))
    assert st_done.status_code == 200
    assert st_done.json()["state"] == "COMPLETED"
    assert st_done.json()["target_position_ms"] == 5_450_000

    # Sole active participant calibration after 2 agreeing hits (±2%) + >=15s live
    solo_created = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(provider_id="ia", subject_id="ia_solo", canonical_duration_ms=None, host_alias="Solo"),
        headers=_headers("inst_solo_host"),
    )
    solo_token = solo_created.json()["invite_token"]
    clock.advance(60_000)  # LIVE at T+0
    solo_hb1 = client.post(
        f"/watch-party/v1/rooms/{solo_token}/heartbeat",
        json={"reported_duration_ms": 3_600_000},
        headers=_headers("inst_solo_host"),
    )
    assert solo_hb1.json()["duration_source"] == "fallback_default"

    # Disagreeing 2nd hit (>2% diff) resets hit count and does NOT lock
    clock.advance(20_000)  # T+20s (>=15s)
    solo_hb_mismatch = client.post(
        f"/watch-party/v1/rooms/{solo_token}/heartbeat",
        json={"reported_duration_ms": 1_298_000},
        headers=_headers("inst_solo_host"),
    )
    assert solo_hb_mismatch.json()["duration_source"] == "fallback_default"

    # Even agreeing hit at <15s live does NOT lock
    short_created = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(provider_id="ia", subject_id="ia_solo_short", canonical_duration_ms=None, host_alias="SoloS"),
        headers=_headers("inst_solo_short_host"),
    )
    short_token = short_created.json()["invite_token"]
    clock.advance(60_000)  # LIVE at T+0 (solo_token now T+80s)
    short_hb1 = client.post(
        f"/watch-party/v1/rooms/{short_token}/heartbeat",
        json={"reported_duration_ms": 1_300_000},
        headers=_headers("inst_solo_short_host"),
    )
    assert short_hb1.json()["duration_source"] == "fallback_default"
    clock.advance(10_000)  # T+10s (<15s)
    short_hb2 = client.post(
        f"/watch-party/v1/rooms/{short_token}/heartbeat",
        json={"reported_duration_ms": 1_300_000},
        headers=_headers("inst_solo_short_host"),
    )
    assert short_hb2.json()["duration_source"] == "fallback_default"

    # Agreeing 2nd hit within ±2% at >=15s live locks calibrated duration & updates expiry
    solo_hb3 = client.post(
        f"/watch-party/v1/rooms/{solo_token}/heartbeat",
        json={"reported_duration_ms": 1_310_000},
        headers=_headers("inst_solo_host"),
    )
    assert solo_hb3.json()["duration_source"] == "calibrated"
    assert solo_hb3.json()["duration_ms"] == 1_310_000
    expected_exp = solo_hb3.json()["playback_started_at_ms"] + 1_310_000 + 7 * 24 * 60 * 60 * 1000
    stored_exp = db.execute_sql(
        "SELECT expires_at_ms FROM lb_watch_party_rooms WHERE invite_token = ?",
        (solo_token,),
    )[0][0]
    assert stored_exp == expected_exp

    # Invalid/out-of-range duration reports and retroactive completion are ignored
    inv_created = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(
            content_type="episode",
            provider_id="moviebox",
            subject_id="ep_client_canon",
            season_number=23,
            episode_number=1,
            canonical_duration_ms=4_500_000,
            host_alias="FamilyHost",
        ),
        headers=_headers("inst_ep_recal_host"),
    )
    assert inv_created.status_code == 201
    ep_token = inv_created.json()["invite_token"]
    assert inv_created.json()["duration_source"] == "client_canonical"
    assert inv_created.json()["duration_ms"] == 4_500_000
    clock.advance(60_000)  # LIVE T+0
    clock.advance(10 * 60 * 1000)  # LIVE T+10m
    # Too short (<3m) ignored
    ep_bad = client.post(
        f"/watch-party/v1/rooms/{ep_token}/heartbeat",
        json={"reported_duration_ms": 60_000},
        headers=_headers("inst_ep_recal_host"),
    )
    assert ep_bad.json()["duration_source"] == "client_canonical"
    # <= live_elapsed (5m <= 10m) must NOT retroactively complete
    for _ in range(2):
        ep_retro = client.post(
            f"/watch-party/v1/rooms/{ep_token}/heartbeat",
            json={"reported_duration_ms": 5 * 60 * 1000},
            headers=_headers("inst_ep_recal_host"),
        )
        assert ep_retro.json()["state"] == "LIVE"
        assert ep_retro.json()["duration_source"] == "client_canonical"
    # Valid Family Guy ~21.6m recalibrates legacy client_canonical episode after 2 agreeing reports
    ep_ok1 = client.post(
        f"/watch-party/v1/rooms/{ep_token}/heartbeat",
        json={"reported_duration_ms": 1_298_135},
        headers=_headers("inst_ep_recal_host"),
    )
    assert ep_ok1.json()["duration_source"] == "client_canonical"
    ep_ok2 = client.post(
        f"/watch-party/v1/rooms/{ep_token}/heartbeat",
        json={"reported_duration_ms": 1_300_000},
        headers=_headers("inst_ep_recal_host"),
    )
    assert ep_ok2.json()["duration_source"] == "calibrated"
    assert ep_ok2.json()["duration_ms"] == 1_300_000

    # Pruning deletes expired rooms + participants
    future_prune_ms = clock() + 10 * 24 * 60 * 60 * 1000
    assert db.execute_sql("SELECT COUNT(*) FROM lb_watch_party_rooms")[0][0] == 4
    assert db.execute_sql("SELECT COUNT(*) FROM lb_watch_party_participants")[0][0] == 6
    prune_res = db.prune_expired_docs(now_ms=future_prune_ms, force=True)
    assert prune_res["watch_party_rooms_deleted"] == 4
    assert db.execute_sql("SELECT COUNT(*) FROM lb_watch_party_rooms")[0][0] == 0
    assert db.execute_sql("SELECT COUNT(*) FROM lb_watch_party_participants")[0][0] == 0


# ---------------------------------------------------------------------------
# 7. Auth paths (AppCheck, account, guest allowlist, website share metadata)
# ---------------------------------------------------------------------------

def test_auth_paths_and_website_share_metadata(wp_env, monkeypatch: pytest.MonkeyPatch):
    client = wp_env["client"]

    # Confirm Watch Party mobile routes retain the Firebase guest auth path
    expected_guest_routes = {
        ("POST", "/watch-party/v1/rooms"): "watch_party_create",
        ("GET", "/watch-party/v1/rooms/my-active"): "watch_party_poll",
        ("GET", "/watch-party/v1/rooms/history"): "watch_party_poll",
        ("GET", "/watch-party/v1/rooms/{invite_token}"): "watch_party_poll",
        ("POST", "/watch-party/v1/rooms/{invite_token}/join"): "watch_party_join",
        ("POST", "/watch-party/v1/rooms/{invite_token}/verify-passcode"): "watch_party_join",
        ("GET", "/watch-party/v1/rooms/{invite_token}/state"): "watch_party_poll",
        ("POST", "/watch-party/v1/rooms/{invite_token}/heartbeat"): "watch_party_poll",
        ("POST", "/watch-party/v1/rooms/{invite_token}/leave"): "watch_party_join",
        ("POST", "/watch-party/v1/rooms/{invite_token}/cancel"): "watch_party_join",
        ("PUT", "/watch-party/v1/rooms/{invite_token}/queue"): "watch_party_join",
        ("POST", "/watch-party/v1/rooms/{invite_token}/queue/advance"): "watch_party_join",
        ("POST", "/watch-party/v1/rooms/{invite_token}/reactions"): "watch_party_react",
        ("GET", "/watch-party/v1/rooms/{invite_token}/reactions"): "watch_party_react",
        ("GET", "/watch-party/v1/rooms/{invite_token}/reactions/stream"): "watch_party_react",
    }
    for key, cat in expected_guest_routes.items():
        assert security.GUEST_ALLOWED_ROUTES[key] == cat
    assert security._GUEST_CATEGORY_LIMITS["watch_party_create"] == (8, 16, 300.0)
    assert security._GUEST_CATEGORY_LIMITS["watch_party_join"] == (20, 40, 60.0)
    assert security._GUEST_CATEGORY_LIMITS["watch_party_poll"] == (40, 80, 60.0)
    assert security._GUEST_CATEGORY_LIMITS["watch_party_react"] == (60, 120, 60.0)

    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "123456789")
    monkeypatch.setenv("LATERBOX_SHARE_METADATA_KEY", "share-key-wp-test")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "0")

    monkeypatch.setattr(
        security,
        "verify_app_check_token",
        lambda token, project_number, allowed_app_ids=None: {"sub": "app_123"} if token == "good_appcheck" else (_ for _ in ()).throw(ValueError("bad")),
    )
    monkeypatch.setattr(
        security,
        "verify_firebase_user_id_token",
        lambda token: {"uid": "acct_u1", "email": "a@example.com", "firebase": {"sign_in_provider": "google.com"}}
        if token == "good_user"
        else (_ for _ in ()).throw(ValueError("bad")),
    )
    monkeypatch.setattr(
        security,
        "verify_firebase_guest_id_token",
        lambda token: {"uid": "guest_u1", "firebase": {"sign_in_provider": "anonymous"}}
        if token == "good_guest"
        else (_ for _ in ()).throw(ValueError("bad")),
    )

    # Unauthenticated rejected
    assert client.post("/watch-party/v1/rooms", json=_create_payload()).status_code == 401

    # AppCheck path creates a locked room
    ac_res = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(passcode="Secret42", host_alias="SecretHostAlias"),
        headers={"X-Firebase-AppCheck": "good_appcheck", "X-Laterbox-Install-Id": "inst_ac_1"},
    )
    assert ac_res.status_code == 201
    token = ac_res.json()["invite_token"]

    # Signed-in account joins & sees my-active
    acct_join = client.post(
        f"/watch-party/v1/rooms/{token}/join",
        json={"alias": "AcctMember", "passcode": "Secret42"},
        headers={"X-Laterbox-User-Token": "good_user"},
    )
    assert acct_join.status_code == 200
    my_active = client.get("/watch-party/v1/rooms/my-active", headers={"X-Laterbox-User-Token": "good_user"})
    assert my_active.status_code == 200
    assert [r["invite_token"] for r in my_active.json()["rooms"]] == [token]

    # Anonymous guest allowed on preview & join
    guest_prev = client.get(f"/watch-party/v1/rooms/{token}", headers={"X-Firebase-Auth": "good_guest"})
    assert guest_prev.status_code == 200
    assert guest_prev.json()["participants"] == []

    # Invalid/unknown token returns 404 room_not_found
    assert client.get("/watch-party/v1/rooms/bad", headers={"X-Firebase-Auth": "good_guest"}).status_code == 404
    assert client.get("/watch-party/v1/rooms/bad", headers={"X-Firebase-Auth": "good_guest"}).json()["detail"]["code"] == "room_not_found"
    assert client.get("/watch-party/v1/rooms/AAAAAAAAAAAAAAAAAAAA", headers={"X-Firebase-Auth": "good_guest"}).status_code == 404

    # A Firebase-authenticated guest can host, but room mutations still require host membership.
    guest_headers = {"X-Firebase-Auth": "good_guest"}
    guest_room = client.post("/watch-party/v1/rooms", json=_create_payload(), headers=guest_headers)
    assert guest_room.status_code == 201
    guest_room_json = guest_room.json()
    queue_path = f"/watch-party/v1/rooms/{guest_room_json['invite_token']}/queue"
    guest_session = guest_room_json["my_participant"]["session_id"]
    updated = client.put(
        queue_path, json={"expected_revision": 0, "queue": [], "session_id": guest_session},
        headers=guest_headers,
    )
    assert updated.status_code == 200
    advance = client.post(
        f"{queue_path}/advance", json={"expected_revision": 1, "session_id": guest_session},
        headers=guest_headers,
    )
    assert advance.status_code == 409
    assert advance.json()["detail"]["code"] == "no_next_item"

    # Website share metadata endpoint requires X-Laterbox-Share-Key
    assert client.get(f"/share/v1/watch-party/{token}").status_code == 401
    assert client.get(f"/share/v1/watch-party/{token}", headers={"X-Laterbox-Share-Key": "wrong"}).status_code == 401

    share_ok = client.get(f"/share/v1/watch-party/{token}", headers={"X-Laterbox-Share-Key": "share-key-wp-test"})
    assert share_ok.status_code == 200
    share_body = share_ok.json()
    expected_keys = {
        "invite_token",
        "party_name",
        "state",
        "content_type",
        "content_title",
        "episode_title",
        "season_number",
        "episode_number",
        "poster_url",
        "scheduled_start_at_ms",
        "requires_passcode",
        "active_participant_count",
        "server_time_ms",
    }
    assert set(share_body.keys()) == expected_keys
    assert share_body["requires_passcode"] is True
    assert share_body["active_participant_count"] == 2
    assert "SecretHostAlias" not in str(share_body)
    assert "AcctMember" not in str(share_body)
    assert "Secret42" not in str(share_body)
    assert "room_id" not in str(share_body)

    # Share endpoint returns 404 on unknown/invalid token
    assert client.get("/share/v1/watch-party/bad", headers={"X-Laterbox-Share-Key": "share-key-wp-test"}).status_code == 404
    assert client.get("/share/v1/watch-party/AAAAAAAAAAAAAAAAAAAA", headers={"X-Laterbox-Share-Key": "share-key-wp-test"}).status_code == 404


def test_persistent_active_rooms_history_rehost_and_one_hosted_party(wp_env, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LATERBOX_SHARE_METADATA_KEY", "share-key-wp-test")

    client = wp_env["client"]
    clock = wp_env["clock"]
    repo = wp_env["repo"]

    # 1. Host creates scheduled passcode-protected party
    sched_at = clock.now_ms + 15 * 60 * 1000
    c1 = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(
            party_name="Sci-Fi Night",
            start_mode="scheduled",
            scheduled_start_at_ms=sched_at,
            passcode="dune2026",
            host_alias="HostOne",
            canonical_duration_ms=60 * 60 * 1000,
        ),
        headers=_headers("inst_host_persist"),
    )
    assert c1.status_code == 201
    token1 = c1.json()["invite_token"]
    assert c1.json()["start_mode"] == "scheduled"

    # Guest joins
    g1 = client.post(
        f"/watch-party/v1/rooms/{token1}/join",
        json={"alias": "GuestOne", "passcode": "dune2026"},
        headers=_headers("inst_guest_persist"),
    )
    assert g1.status_code == 200

    # 2. One-active-hosted-party blocks 2nd creation while SCHEDULED (and does not burn rate limit)
    dup = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(party_name="Second Party", start_mode="now"),
        headers=_headers("inst_host_persist"),
    )
    assert dup.status_code == 409
    dup_detail = dup.json()["detail"]
    assert dup_detail["code"] == "active_hosted_party_exists"
    assert dup_detail["active_room"]["invite_token"] == token1
    assert dup_detail["active_room"]["party_name"] == "Sci-Fi Night"
    assert dup_detail["active_room"]["state"] == "SCHEDULED"

    # 3. Host can STILL join another person's room while hosting
    other = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(party_name="Other Host Party", host_alias="HostTwo"),
        headers=_headers("inst_other_host"),
    )
    assert other.status_code == 201
    other_token = other.json()["invite_token"]
    join_other = client.post(
        f"/watch-party/v1/rooms/{other_token}/join",
        json={"alias": "VisitingHost"},
        headers=_headers("inst_host_persist"),
    )
    assert join_other.status_code == 200

    # 4. Advance to LIVE, then BOTH host and guest leave -> 0 active participants
    clock.now_ms = sched_at + 10_000
    assert client.post(f"/watch-party/v1/rooms/{token1}/leave", headers=_headers("inst_host_persist")).status_code == 200
    assert client.post(f"/watch-party/v1/rooms/{token1}/leave", headers=_headers("inst_guest_persist")).status_code == 200

    # Room remains in my-active for BOTH host and guest even with presence='left' and 0 active participants
    host_active = client.get("/watch-party/v1/rooms/my-active", headers=_headers("inst_host_persist"))
    assert host_active.status_code == 200
    host_active_map = {r["invite_token"]: r for r in host_active.json()["rooms"]}
    assert token1 in host_active_map
    assert host_active_map[token1]["state"] == "LIVE"
    assert host_active_map[token1]["active_participant_count"] == 0
    assert host_active_map[token1]["can_rejoin"] is True
    assert host_active_map[token1]["my_participant"]["presence"] == "left"

    guest_active = client.get("/watch-party/v1/rooms/my-active", headers=_headers("inst_guest_persist"))
    assert guest_active.status_code == 200
    assert [r["invite_token"] for r in guest_active.json()["rooms"]] == [token1]
    assert guest_active.json()["rooms"][0]["can_rejoin"] is True

    # Host STILL cannot create a second room after leaving the LIVE room
    dup_live = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(party_name="Duplicate Live"),
        headers=_headers("inst_host_persist"),
    )
    assert dup_live.status_code == 409
    assert dup_live.json()["detail"]["code"] == "active_hosted_party_exists"

    # Also remains visible when presence='inactive'
    rejoin_h = client.post(f"/watch-party/v1/rooms/{token1}/join", json={}, headers=_headers("inst_host_persist"))
    assert rejoin_h.status_code == 200
    clock.advance(60_000)  # exceeds STALE_PRESENCE_MS -> inactive
    host_active_inactive = client.get("/watch-party/v1/rooms/my-active", headers=_headers("inst_host_persist"))
    h_room = next(r for r in host_active_inactive.json()["rooms"] if r["invite_token"] == token1)
    assert h_room["my_participant"]["presence"] == "inactive"
    assert h_room["is_member"] is True

    # Share metadata returns 200 for LIVE
    monkeypatch_share = {"X-Laterbox-Share-Key": "share-key-wp-test"}
    sm_live = client.get(f"/share/v1/watch-party/{token1}", headers=monkeypatch_share)
    assert sm_live.status_code == 200
    assert sm_live.json()["state"] == "LIVE"

    # 5. Advance past completion -> room leaves my-active and enters history
    clock.now_ms = sched_at + 60 * 60 * 1000 + 5_000
    host_active_after = client.get("/watch-party/v1/rooms/my-active", headers=_headers("inst_host_persist"))
    assert token1 not in [r["invite_token"] for r in host_active_after.json()["rooms"]]

    # History for host & guest classifies roles properly and leaks no secrets
    host_hist = client.get("/watch-party/v1/rooms/history?limit=15", headers=_headers("inst_host_persist"))
    assert host_hist.status_code == 200
    hist_items = host_hist.json()["rooms"]
    t1_host_hist = next(i for i in hist_items if i["invite_token"] == token1)
    assert t1_host_hist["state"] == "COMPLETED"
    assert t1_host_hist["my_role"] == "host"
    assert t1_host_hist["my_alias"] == "HostOne"
    assert t1_host_hist["duration_source"] == "client_canonical"
    assert t1_host_hist["start_mode"] == "scheduled"
    assert t1_host_hist["requires_passcode"] is True
    assert "passcode_hash" not in str(t1_host_hist)
    assert "session_id" not in str(t1_host_hist)
    assert "room_id" not in str(t1_host_hist)

    guest_hist = client.get("/watch-party/v1/rooms/history?limit=15", headers=_headers("inst_guest_persist"))
    assert guest_hist.status_code == 200
    assert len(guest_hist.json()["rooms"]) == 1
    assert guest_hist.json()["rooms"][0]["my_role"] == "guest"
    assert guest_hist.json()["rooms"][0]["my_alias"] == "GuestOne"

    # 6. Now host CAN create a new room (and concurrent creates allow exactly 1x201 and 3x409)
    def _try_create(idx: int):
        return client.post(
            "/watch-party/v1/rooms",
            json=_create_payload(party_name=f"Concurrent {idx}"),
            headers=_headers("inst_host_persist"),
        ).status_code

    with ThreadPoolExecutor(max_workers=4) as pool:
        statuses = list(pool.map(_try_create, range(4)))
    assert sorted(statuses) == [201, 409, 409, 409]

    # Cancel that newly created room -> appears in history, pagination works (limit=1)
    new_active = [r for r in client.get("/watch-party/v1/rooms/my-active", headers=_headers("inst_host_persist")).json()["rooms"] if r["my_participant"]["role"] == "host"]
    assert len(new_active) == 1
    tok_cancel = new_active[0]["invite_token"]
    assert client.post(f"/watch-party/v1/rooms/{tok_cancel}/cancel", headers=_headers("inst_host_persist")).status_code == 200

    p1 = client.get("/watch-party/v1/rooms/history?limit=1", headers=_headers("inst_host_persist")).json()
    assert len(p1["rooms"]) == 1
    assert p1["has_more"] is True
    assert p1["next_cursor"]
    p2 = client.get(f"/watch-party/v1/rooms/history?limit=1&cursor={p1['next_cursor']}", headers=_headers("inst_host_persist")).json()
    assert len(p2["rooms"]) >= 1
    assert p2["rooms"][0]["invite_token"] != p1["rooms"][0]["invite_token"]

    # Share metadata returns 200 for COMPLETED/CANCELLED and 410 for EXPIRED
    sm_cancelled = client.get(f"/share/v1/watch-party/{tok_cancel}", headers=monkeypatch_share)
    assert sm_cancelled.status_code == 200
    assert sm_cancelled.json()["state"] == "CANCELLED"

    clock.advance(8 * 24 * 60 * 60 * 1000)
    sm_expired = client.get(f"/share/v1/watch-party/{tok_cancel}", headers=monkeypatch_share)
    assert sm_expired.status_code == 410
    assert sm_expired.json()["detail"]["code"] == "room_expired"

    # Malformed cursor returns 400
    assert client.get("/watch-party/v1/rooms/history?cursor=badcursor", headers=_headers("inst_host_persist")).status_code == 400
    _ = repo


def test_start_mode_migration_on_legacy_sqlite_table(tmp_path: Path):
    import sqlite3

    legacy_db = str(tmp_path / "legacy.db")
    conn = sqlite3.connect(legacy_db)
    conn.execute(
        """
        CREATE TABLE lb_watch_party_rooms (
            room_id TEXT PRIMARY KEY,
            invite_token TEXT NOT NULL UNIQUE,
            party_name TEXT NOT NULL,
            host_identity_key TEXT NOT NULL,
            content_type TEXT NOT NULL,
            provider_id TEXT NOT NULL,
            subject_id TEXT NOT NULL,
            season_number INTEGER,
            episode_number INTEGER,
            content_title TEXT NOT NULL,
            episode_title TEXT,
            poster_url TEXT,
            backdrop_url TEXT,
            release_year TEXT,
            duration_ms INTEGER NOT NULL,
            duration_source TEXT NOT NULL,
            scheduled_start_at_ms INTEGER NOT NULL,
            playback_started_at_ms INTEGER,
            state TEXT NOT NULL,
            passcode_hash TEXT,
            created_at_ms INTEGER NOT NULL,
            updated_at_ms INTEGER NOT NULL,
            completed_at_ms INTEGER,
            expires_at_ms INTEGER NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()

    client_db = SqliteFirestoreClient(legacy_db)
    try:
        cols = {row[1] for row in client_db._conn.execute("PRAGMA table_info(lb_watch_party_rooms);").fetchall()}
        assert "start_mode" in cols
    finally:
        client_db.close()


def test_create_start_now_samples_fresh_clock_after_slow_runtime_lookup(wp_env, monkeypatch):
    client = wp_env["client"]
    clock = wp_env["clock"]

    def slow_lookup(subject_id: str) -> Dict[str, Any]:
        # Simulate a slow upstream MovieBox details lookup taking 18 seconds.
        clock.advance(18_000)
        return {"subject": {"duration": 7200}}

    monkeypatch.setattr(watch_party_routes, "_runtime_lookup_fn", slow_lookup)

    res = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(start_mode="now", subject_id="slow-lookup-movie"),
        headers=_headers("inst_slow_lookup_host"),
    )
    assert res.status_code == 201
    room = res.json()
    expected_now = BASE_NOW_MS + 18_000
    assert room["server_time_ms"] == expected_now
    assert room["scheduled_start_at_ms"] == expected_now + IMMEDIATE_LEAD_SECONDS * 1000
    assert room["duration_ms"] == 7_200_000
    assert room["duration_source"] == "canonical"

    # At exact scheduled_start_at_ms, heartbeat immediately transitions room to LIVE.
    clock.advance(IMMEDIATE_LEAD_SECONDS * 1000)
    hb = client.post(
        f"/watch-party/v1/rooms/{room['invite_token']}/heartbeat",
        json={"session_id": room["my_participant"]["session_id"]},
        headers=_headers("inst_slow_lookup_host"),
    )
    assert hb.status_code == 200
    live = hb.json()
    assert live["state"] == "LIVE"
    assert live["playback_started_at_ms"] == room["scheduled_start_at_ms"]
    assert live["target_position_ms"] == 0


def test_queue_sync_host_permissions_and_authoritative_timing(wp_env):
    client, clock = wp_env["client"], wp_env["clock"]
    host, guest = _headers("inst_queue_host"), _headers("inst_queue_guest")

    def movie(subject_id: str) -> Dict[str, Any]:
        return {
            "content_type": "movie",
            "provider_id": "moviebox",
            "subject_id": subject_id,
            "content_title": f"Movie {subject_id}",
            "canonical_duration_ms": 3_600_000,
        }

    second, third, fourth = (movie(subject) for subject in ("998878", "998879", "998880"))
    creation = client.post(
        "/watch-party/v1/rooms",
        json=_create_payload(queue=[second, third], canonical_duration_ms=3_600_000),
        headers=host,
    )
    assert creation.status_code == 201, creation.text
    initial = creation.json()
    path = f"/watch-party/v1/rooms/{initial['invite_token']}"
    host_session = initial["my_participant"]["session_id"]
    joined = client.post(f"{path}/join", headers=guest, json={"alias": "Guest"})
    assert joined.status_code == 200
    assert [item["subject_id"] for item in joined.json()["queue"]] == ["998878", "998879"]

    clock.advance(60_000)
    assert client.put(f"{path}/queue", headers=guest, json={"expected_revision": 0, "queue": []}).status_code == 403
    assert client.post(f"{path}/queue/advance", headers=guest, json={"expected_revision": 0}).status_code == 403

    edited = client.put(
        f"{path}/queue", headers=host, json={"expected_revision": 0, "session_id": host_session, "queue": [third, second, fourth]},
    )
    assert edited.status_code == 200, edited.text
    assert edited.json()["queue_revision"] == 1
    assert edited.json()["subject_id"] == initial["subject_id"]
    assert client.post(f"{path}/queue/advance", headers=host, json={"expected_revision": 0, "session_id": host_session}).status_code == 409

    onward = client.post(f"{path}/queue/advance", headers=host, json={"expected_revision": 1, "session_id": host_session})
    assert onward.status_code == 200, onward.text
    advanced = onward.json()
    assert advanced["subject_id"] == third["subject_id"]
    assert advanced["queue_position"] == 1
    assert advanced["queue_revision"] == 2
    assert advanced["target_position_ms"] == 0
    assert advanced["invite_token"] == initial["invite_token"]
    assert len(advanced["queue"]) == 2

    rejoined = client.post(f"{path}/join", headers=host, json={}).json()
    new_session = rejoined["my_participant"]["session_id"]
    obsolete = client.put(
        f"{path}/queue", headers=host, json={"expected_revision": 2, "session_id": host_session, "queue": []},
    )
    assert obsolete.status_code == 409
    assert obsolete.json()["detail"]["code"] == "session_superseded"
    client.post(f"{path}/leave", headers=host, json={"session_id": new_session})
    departed = client.post(
        f"{path}/queue/advance", headers=host, json={"expected_revision": 2, "session_id": new_session},
    )
    assert departed.status_code == 403
    assert departed.json()["detail"]["code"] == "not_member"

    clock.advance(advanced["duration_ms"] + 2_500)
    guest_state = client.post(
        f"{path}/heartbeat", headers=guest,
        json={"queue_position": 1, "reported_duration_ms": 7_200_000},
    )
    assert guest_state.status_code == 200, guest_state.text
    state = guest_state.json()
    assert state["state"] == "LIVE"
    assert state["subject_id"] == second["subject_id"]
    assert state["queue_position"] == 2
    assert state["queue_revision"] == 3
    assert state["target_position_ms"] == 2_500
    assert state["duration_ms"] == second["canonical_duration_ms"]

    clock.advance(state["duration_ms"] * 2)
    finished = client.get(f"{path}/state", headers=guest).json()
    assert finished["state"] == "COMPLETED"
    assert finished["subject_id"] == fourth["subject_id"]
    assert finished["queue"] == []
