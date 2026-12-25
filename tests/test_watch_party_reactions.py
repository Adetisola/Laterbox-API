"""Tests for Laterbox Watch Party ephemeral reactions (REST + SSE + pruning + security)."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest
from fastapi.testclient import TestClient

import api
import security
from storage.sqlite_firestore import SqliteFirestoreClient
from watch_party import routes as watch_party_routes
from watch_party.repository import (
    MAX_REACTIONS_PER_ROOM,
    REACTION_TTL_MS,
    WatchPartyRepository,
    set_watch_party_repository_for_testing,
)
from watch_party.validation import ALLOWED_REACTION_IDS

BASE_NOW_MS = 1_766_700_000_000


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
def rx_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = str(tmp_path / "wp_reactions.db")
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
    monkeypatch.setattr(watch_party_routes, "_runtime_lookup_fn", None)

    client = TestClient(api.app)
    try:
        yield {"db": db, "clock": clock, "repo": repo, "client": client}
    finally:
        set_watch_party_repository_for_testing(None)
        db.close()


def _headers(install_id: str) -> Dict[str, str]:
    return {"X-Laterbox-Install-Id": install_id}


def _create_live_room(client: TestClient, clock: _FakeClock, host_id: str = "inst_rx_host") -> Dict[str, Any]:
    res = client.post(
        "/watch-party/v1/rooms",
        json={
            "party_name": "Reaction Night",
            "content_type": "episode",
            "provider_id": "ia",
            "subject_id": "ia_ep_1",
            "season_number": 1,
            "episode_number": 1,
            "content_title": "Test Show",
            "start_mode": "now",
        },
        headers=_headers(host_id),
    )
    assert res.status_code == 201
    room = res.json()
    clock.advance(60_000)
    return room


def test_all_15_reaction_ids_invalid_and_cross_room_isolation(rx_env):
    client = rx_env["client"]
    clock = rx_env["clock"]

    r1 = _create_live_room(client, clock, "inst_r1_host")
    tok1 = r1["invite_token"]
    h1_sess = r1["my_participant"]["session_id"]

    # Join guest in room 1
    g1 = client.post(f"/watch-party/v1/rooms/{tok1}/join", json={"alias": "GuestA"}, headers=_headers("inst_r1_guest"))
    assert g1.status_code == 200
    g1_sess = g1.json()["my_participant"]["session_id"]

    # Room 2 for isolation check
    r2 = _create_live_room(client, clock, "inst_r2_host")
    tok2 = r2["invite_token"]

    # All 15 allowed reaction IDs succeed (split across host & guest to stay under 10/10s limiter)
    assert len(ALLOWED_REACTION_IDS) == 15
    sent_ids: List[int] = []
    for idx, reaction_id in enumerate(ALLOWED_REACTION_IDS):
        sender_headers = _headers("inst_r1_host") if idx % 2 == 0 else _headers("inst_r1_guest")
        sender_sess = h1_sess if idx % 2 == 0 else g1_sess
        res = client.post(
            f"/watch-party/v1/rooms/{tok1}/reactions",
            json={"reaction_id": reaction_id, "session_id": sender_sess},
            headers=sender_headers,
        )
        assert res.status_code == 201, reaction_id
        body = res.json()
        assert body["reaction_id"] == reaction_id
        assert set(body.keys()) == {"event_id", "participant_id", "reaction_id", "created_at_ms"}
        sent_ids.append(body["event_id"])

    # Invalid IDs rejected with 400
    for bad in ("", "unknown", "❤️", "HEART", "x" * 40, None):
        bad_res = client.post(
            f"/watch-party/v1/rooms/{tok1}/reactions",
            json={"reaction_id": bad, "session_id": h1_sess},
            headers=_headers("inst_r1_host"),
        )
        assert bad_res.status_code == 400
        assert bad_res.json()["detail"]["code"] == "invalid_reaction"

    # Late joiner polling without after_id or after_id=0 gets empty events + latest_event_id
    late_none = client.get(f"/watch-party/v1/rooms/{tok1}/reactions", headers=_headers("inst_r1_guest"))
    assert late_none.status_code == 200
    assert late_none.json()["events"] == []
    assert late_none.json()["latest_event_id"] == sent_ids[-1]

    late_zero = client.get(f"/watch-party/v1/rooms/{tok1}/reactions?after_id=0", headers=_headers("inst_r1_guest"))
    assert late_zero.status_code == 200
    assert late_zero.json()["events"] == []
    assert late_zero.json()["latest_event_id"] == sent_ids[-1]

    # Polling with since_ms catches events from an empty-room transition
    since_page = client.get(
        f"/watch-party/v1/rooms/{tok1}/reactions?after_id=0&since_ms={clock()}",
        headers=_headers("inst_r1_guest"),
    )
    assert since_page.status_code == 200
    assert len(since_page.json()["events"]) == 15

    # Cursor polling after first event returns remaining 14 in order
    cursor_page = client.get(
        f"/watch-party/v1/rooms/{tok1}/reactions?after_id={sent_ids[0]}&limit=50",
        headers=_headers("inst_r1_guest"),
    )
    assert cursor_page.status_code == 200
    ev_ids = [e["event_id"] for e in cursor_page.json()["events"]]
    assert ev_ids == sent_ids[1:]

    # Cross-room isolation: room 2 sees none of room 1's events
    r2_page = client.get(
        f"/watch-party/v1/rooms/{tok2}/reactions?after_id={sent_ids[0]}",
        headers=_headers("inst_r2_host"),
    )
    assert r2_page.status_code == 200
    assert r2_page.json()["events"] == []
    assert r2_page.json()["latest_event_id"] == 0


def test_reaction_rate_limit_membership_session_and_terminal_states(rx_env):
    client = rx_env["client"]
    clock = rx_env["clock"]

    # Scheduled room rejects reactions with 409 room_not_live
    sched = client.post(
        "/watch-party/v1/rooms",
        json={
            "party_name": "Scheduled Room",
            "content_type": "movie",
            "provider_id": "ia",
            "subject_id": "ia_sched_rx",
            "content_title": "Movie",
            "start_mode": "now",
        },
        headers=_headers("inst_rl_host"),
    ).json()
    sched_tok = sched["invite_token"]
    not_live = client.post(
        f"/watch-party/v1/rooms/{sched_tok}/reactions",
        json={"reaction_id": "fire"},
        headers=_headers("inst_rl_host"),
    )
    assert not_live.status_code == 409
    assert not_live.json()["detail"]["code"] == "room_not_live"

    # Advance to LIVE
    clock.advance(60_000)

    # Non-member rejected 403
    stranger = client.post(
        f"/watch-party/v1/rooms/{sched_tok}/reactions",
        json={"reaction_id": "fire"},
        headers=_headers("inst_rl_stranger"),
    )
    assert stranger.status_code == 403
    assert stranger.json()["detail"]["code"] == "not_member"

    # Guest joins, then rejoins to supersede old session
    g_join1 = client.post(f"/watch-party/v1/rooms/{sched_tok}/join", json={"alias": "G1"}, headers=_headers("inst_rl_g1")).json()
    old_sess = g_join1["my_participant"]["session_id"]
    g_join2 = client.post(f"/watch-party/v1/rooms/{sched_tok}/join", json={}, headers=_headers("inst_rl_g1")).json()
    new_sess = g_join2["my_participant"]["session_id"]
    assert old_sess != new_sess

    superseded_post = client.post(
        f"/watch-party/v1/rooms/{sched_tok}/reactions",
        json={"reaction_id": "heart", "session_id": old_sess},
        headers=_headers("inst_rl_g1"),
    )
    assert superseded_post.status_code == 409
    assert superseded_post.json()["detail"]["code"] == "session_superseded"

    superseded_get = client.get(
        f"/watch-party/v1/rooms/{sched_tok}/reactions?session_id={old_sess}",
        headers=_headers("inst_rl_g1"),
    )
    assert superseded_get.status_code == 409
    assert superseded_get.json()["detail"]["code"] == "session_superseded"

    # Rate limit: max 10 reactions per 10s per participant per room -> 11th is 429
    for _ in range(10):
        ok = client.post(
            f"/watch-party/v1/rooms/{sched_tok}/reactions",
            json={"reaction_id": "clap", "session_id": new_sess},
            headers=_headers("inst_rl_g1"),
        )
        assert ok.status_code == 201
    limited = client.post(
        f"/watch-party/v1/rooms/{sched_tok}/reactions",
        json={"reaction_id": "clap", "session_id": new_sess},
        headers=_headers("inst_rl_g1"),
    )
    assert limited.status_code == 429
    assert limited.json()["detail"]["code"] == "rate_limited"
    assert "retry-after" in {k.lower() for k in limited.headers}

    # Leaving participant gets 403
    assert client.post(f"/watch-party/v1/rooms/{sched_tok}/leave", headers=_headers("inst_rl_g1")).status_code == 200
    left_post = client.post(
        f"/watch-party/v1/rooms/{sched_tok}/reactions",
        json={"reaction_id": "fire"},
        headers=_headers("inst_rl_g1"),
    )
    assert left_post.status_code == 403
    assert left_post.json()["detail"]["code"] == "not_member"

    # Cancelled room rejects reactions with 409 room_cancelled
    assert client.post(f"/watch-party/v1/rooms/{sched_tok}/cancel", headers=_headers("inst_rl_host")).status_code == 200
    cancelled_post = client.post(
        f"/watch-party/v1/rooms/{sched_tok}/reactions",
        json={"reaction_id": "fire"},
        headers=_headers("inst_rl_host"),
    )
    assert cancelled_post.status_code == 409
    assert cancelled_post.json()["detail"]["code"] == "room_cancelled"

    # Completed room rejects reactions with 409 room_completed
    r_done = _create_live_room(client, clock, "inst_done_host")
    clock.advance(76 * 60 * 1000)
    done_post = client.post(
        f"/watch-party/v1/rooms/{r_done['invite_token']}/reactions",
        json={"reaction_id": "skull"},
        headers=_headers("inst_done_host"),
    )
    assert done_post.status_code == 409
    assert done_post.json()["detail"]["code"] == "room_completed"


def test_reaction_ttl_pruning_and_per_room_cap(rx_env):
    client = rx_env["client"]
    clock = rx_env["clock"]
    db: SqliteFirestoreClient = rx_env["db"]

    r = _create_live_room(client, clock, "inst_prune_host")
    tok = r["invite_token"]
    r_id = db.execute_sql("SELECT room_id FROM lb_watch_party_rooms WHERE invite_token = ?", (tok,))[0][0]

    # Insert 210 reactions directly (avoiding HTTP limiter) and add one via API to trigger cap
    rows = [(r_id, "p_test", "heart", clock(), clock() + REACTION_TTL_MS) for _ in range(210)]
    db.executemany_sql(
        "INSERT INTO lb_watch_party_reactions(room_id, participant_id, reaction_id, created_at_ms, expires_at_ms) VALUES (?, ?, ?, ?, ?)",
        rows,
    )
    assert client.post(
        f"/watch-party/v1/rooms/{tok}/reactions",
        json={"reaction_id": "fire"},
        headers=_headers("inst_prune_host"),
    ).status_code == 201
    count_after_cap = db.execute_sql("SELECT COUNT(*) FROM lb_watch_party_reactions WHERE room_id = ?", (r_id,))[0][0]
    assert count_after_cap == MAX_REACTIONS_PER_ROOM

    # Advance past TTL -> prune deletes expired reactions
    clock.advance(REACTION_TTL_MS + 1_000)
    prune = db.prune_expired_docs(now_ms=clock(), force=True)
    assert prune["watch_party_reactions_deleted"] == MAX_REACTIONS_PER_ROOM
    assert db.execute_sql("SELECT COUNT(*) FROM lb_watch_party_reactions")[0][0] == 0


def test_reaction_sse_ready_live_event_and_room_ended(rx_env):
    client = rx_env["client"]
    clock = rx_env["clock"]
    repo: WatchPartyRepository = rx_env["repo"]

    r = _create_live_room(client, clock, "inst_sse_host")
    tok = r["invite_token"]
    g = client.post(
        f"/watch-party/v1/rooms/{tok}/join",
        json={"alias": "SseGuest"},
        headers=_headers("inst_sse_guest"),
    ).json()
    guest_sess = g["my_participant"]["session_id"]

    async def _run_sse():
        start_headers: Dict[str, str] = {}
        status_code: List[int] = []
        chunk_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        disconnect_event = asyncio.Event()
        receive_sent = False

        async def _receive():
            nonlocal receive_sent
            if not receive_sent:
                receive_sent = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await disconnect_event.wait()
            return {"type": "http.disconnect"}

        async def _send(message: Dict[str, Any]):
            if message["type"] == "http.response.start":
                status_code.append(int(message["status"]))
                for k, v in message.get("headers", []):
                    start_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
            elif message["type"] == "http.response.body":
                body = message.get("body", b"")
                if body:
                    await chunk_queue.put(body)
                if not message.get("more_body", False):
                    await chunk_queue.put(None)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": f"/watch-party/v1/rooms/{tok}/reactions/stream",
            "raw_path": f"/watch-party/v1/rooms/{tok}/reactions/stream".encode("ascii"),
            "query_string": f"session_id={guest_sess}".encode("ascii"),
            "headers": [(b"x-laterbox-install-id", b"inst_sse_guest")],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        app_task = asyncio.create_task(api.app(scope, _receive, _send))
        received: List[tuple[str, Dict[str, Any]]] = []
        buf = ""

        async def _next_event(timeout: float = 5.0) -> tuple[str, Dict[str, Any]]:
            nonlocal buf
            while True:
                while "\n\n" in buf:
                    frame, buf = buf.split("\n\n", 1)
                    ev_name = ""
                    ev_data = ""
                    for line in frame.splitlines():
                        if line.startswith("event:"):
                            ev_name = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            ev_data = line.split(":", 1)[1].strip()
                    if ev_name and ev_data:
                        return ev_name, json.loads(ev_data)
                chunk = await asyncio.wait_for(chunk_queue.get(), timeout=timeout)
                if chunk is None:
                    raise RuntimeError("SSE stream closed unexpectedly")
                buf += chunk.decode("utf-8")

        try:
            # Wait for ready frame first
            received.append(await _next_event())
            assert status_code == [200]
            assert "text/event-stream" in start_headers.get("content-type", "")
            assert start_headers.get("x-accel-buffering") == "no"
            assert "content-encoding" not in start_headers

            # Send reaction synchronously via repo -> triggers waiter immediately
            await asyncio.to_thread(
                repo.send_reaction,
                invite_token=tok,
                caller_identity_key="install:inst_sse_host",
                reaction_id="mind_blown",
            )
            received.append(await _next_event())

            # Cancel room -> emits room_ended and exits cleanly
            await asyncio.to_thread(
                repo.cancel_room,
                invite_token=tok,
                caller_identity_key="install:inst_sse_host",
            )
            received.append(await _next_event())
            await asyncio.wait_for(app_task, timeout=5.0)
        finally:
            if not app_task.done():
                disconnect_event.set()
                await asyncio.wait_for(app_task, timeout=5.0)

        assert not repo._reaction_waiters
        return received

    events = asyncio.run(_run_sse())
    event_names = [e[0] for e in events]
    assert event_names == ["ready", "reaction", "room_ended"]
    assert events[1][1]["reaction_id"] == "mind_blown"
    assert events[2][1]["room_state"] == "CANCELLED"


def test_reaction_sse_disconnect_unregisters_waiter(rx_env):
    client = rx_env["client"]
    clock = rx_env["clock"]
    repo: WatchPartyRepository = rx_env["repo"]

    r = _create_live_room(client, clock, "inst_disc_host")
    tok = r["invite_token"]

    async def _run_disconnect():
        chunk_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        disconnect_event = asyncio.Event()
        receive_sent = False

        async def _receive():
            nonlocal receive_sent
            if not receive_sent:
                receive_sent = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await disconnect_event.wait()
            return {"type": "http.disconnect"}

        async def _send(message: Dict[str, Any]):
            if message["type"] == "http.response.body":
                body = message.get("body", b"")
                if body:
                    await chunk_queue.put(body)
                if not message.get("more_body", False):
                    await chunk_queue.put(None)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": f"/watch-party/v1/rooms/{tok}/reactions/stream",
            "raw_path": f"/watch-party/v1/rooms/{tok}/reactions/stream".encode("ascii"),
            "query_string": b"",
            "headers": [(b"x-laterbox-install-id", b"inst_disc_host")],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        app_task = asyncio.create_task(api.app(scope, _receive, _send))
        first_chunk = await asyncio.wait_for(chunk_queue.get(), timeout=5.0)
        assert first_chunk is not None and b"event: ready" in first_chunk
        assert len(repo._reaction_waiters) == 1

        disconnect_event.set()
        await asyncio.wait_for(app_task, timeout=5.0)
        assert len(repo._reaction_waiters) == 0

    asyncio.run(_run_disconnect())
