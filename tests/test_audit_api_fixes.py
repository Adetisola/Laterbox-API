"""Regression tests for audit fixes in api.py, storage/sqlite_firestore.py, and watch_party."""

from __future__ import annotations

import os
import tempfile
import unittest

import api
from storage.sqlite_firestore import SqliteFirestoreClient
from watch_party.models import WatchPartyReactionEvent
from watch_party.repository import MAX_REACTIONS_PER_ROOM, WatchPartyRepository


class AuditApiFixesTests(unittest.TestCase):
    def test_dub_executor_isolated_from_shared_executor(self) -> None:
        engine = api.MovieBoxEngine()
        self.assertIsNotNone(engine._dub_executor)
        self.assertIsNot(engine._dub_executor, engine._shared_executor)

    def test_sqlite_filter_pushdown_mixed_types_with_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = SqliteFirestoreClient(os.path.join(tmpdir, "mixed.db"))
            try:
                col = client.collection("mixed_items")
                col.document("text_row").set({"v": "text_gt_int", "tag": "ok"})
                col.document("bool_row").set({"v": True, "tag": "bool"})
                col.document("num_10").set({"v": 10, "tag": "num"})
                col.document("num_20").set({"v": 20, "tag": "num"})

                # In SQLite, TEXT > INTEGER under naive json_extract comparison; with json_type
                # guards, LIMIT 1 must still return a real numeric document.
                res = [s.id for s in col.where("v", ">", 5).limit(1).stream()]
                self.assertEqual(len(res), 1)
                self.assertIn(res[0], {"num_10", "num_20"})

                # String range query must ignore numeric rows when LIMIT is pushed down.
                col.document("str_z").set({"k": "zeta"})
                res_str = [s.id for s in col.where("k", ">", "m").limit(1).stream()]
                self.assertEqual(res_str, ["str_z"])

                # String equality must not coerce numbers or objects.
                col.document("num_str_1").set({"s": 1})
                col.document("real_str_1").set({"s": "1"})
                self.assertEqual([s.id for s in col.where("s", "==", "1").limit(1).stream()], ["real_str_1"])
            finally:
                client.close()

    def test_watch_party_fast_cache_leave_rejoin_and_after_zero_eviction(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "wp.db")
            client = SqliteFirestoreClient(db_path)
            now = [1_700_000_000_000]
            try:
                repo = WatchPartyRepository(client=client, now_ms_fn=lambda: now[0])
                created = repo.create_room(
                    host_identity_key="host:u1",
                    validated={
                        "start_mode": "now",
                        "party_name": "Audit Party",
                        "content_type": "movie",
                        "provider_id": "moviebox",
                        "subject_id": "sub_1",
                        "season_number": None,
                        "episode_number": None,
                        "content_title": "Audit Movie",
                        "episode_title": None,
                        "poster_url": None,
                        "backdrop_url": None,
                        "release_year": 2026,
                        "client_duration_ms": 3_600_000,
                        "scheduled_start_at_ms": now[0],
                        "passcode": None,
                        "host_alias": "Host One",
                    },
                    backend_duration_ms=3_600_000,
                    now_ms=now[0],
                )
                token = created.invite_token
                with client.sql_read() as conn:
                    row = conn.execute(
                        "SELECT room_id FROM lb_watch_party_rooms WHERE invite_token = ?",
                        (token,),
                    ).fetchone()
                room_id = str(row[0])
                now[0] += 120_000  # Advance past start_now lead so room is LIVE

                repo.join_room(
                    invite_token=token,
                    caller_identity_key="guest:u2",
                    client_ip="127.0.0.1",
                    alias="Guest Two",
                )
                with client.sql_read() as conn:
                    srow = conn.execute(
                        "SELECT session_id FROM lb_watch_party_participants WHERE room_id = ? AND identity_key = ?",
                        (room_id, "guest:u2"),
                    ).fetchone()
                sess_1 = str(srow[0])
                self.assertTrue(sess_1)

                # Leaving invalidates the fast-path cache immediately.
                repo.leave_room(
                    invite_token=token,
                    caller_identity_key="guest:u2",
                    session_id=sess_1,
                )
                frames_left, ended_left = repo.try_read_reaction_frames_fast(
                    room_id=room_id,
                    caller_identity_key="guest:u2",
                    session_id=sess_1,
                    after_id=0,
                )
                self.assertIsNone(frames_left)
                self.assertEqual(ended_left, "not_member")

                # Rejoining clears __LEFT__ and supersedes the previous session immediately.
                repo.join_room(
                    invite_token=token,
                    caller_identity_key="guest:u2",
                    client_ip="127.0.0.1",
                )
                with client.sql_read() as conn:
                    srow2 = conn.execute(
                        "SELECT session_id FROM lb_watch_party_participants WHERE room_id = ? AND identity_key = ?",
                        (room_id, "guest:u2"),
                    ).fetchone()
                sess_2 = str(srow2[0])
                self.assertNotEqual(sess_1, sess_2)

                _, ended_old = repo.try_read_reaction_frames_fast(
                    room_id=room_id,
                    caller_identity_key="guest:u2",
                    session_id=sess_1,
                    after_id=0,
                )
                self.assertEqual(ended_old, "session_superseded")

                # Fill ring buffer past eviction so event_id == 1 is evicted; after_id=0 must fall back.
                future_exp = now[0] + 60_000
                for eid in range(1, MAX_REACTIONS_PER_ROOM + 5):
                    repo._publish_reaction_frame(
                        room_id,
                        WatchPartyReactionEvent(
                            event_id=eid,
                            participant_id="wp_p_1",
                            reaction_id="heart",
                            created_at_ms=now[0],
                        ),
                        future_exp,
                    )
                frames_zero, ended_zero = repo.try_read_reaction_frames_fast(
                    room_id=room_id,
                    caller_identity_key="guest:u2",
                    session_id=sess_2,
                    after_id=0,
                )
                self.assertIsNone(frames_zero)
                self.assertIsNone(ended_zero)

                # Advancing time past completion marks the room ended in the fast-path cache.
                now[0] += 3_600_000 + 1_000
                state_after = repo.get_room_state(invite_token=token, caller_identity_key="host:u1")
                self.assertEqual(state_after.state, "COMPLETED")
                _, ended_done = repo.try_read_reaction_frames_fast(
                    room_id=room_id,
                    caller_identity_key="guest:u2",
                    session_id=sess_2,
                    after_id=MAX_REACTIONS_PER_ROOM + 4,
                )
                self.assertEqual(ended_done, "COMPLETED")
            finally:
                client.close()

    def test_catalogue_response_emits_vary_accept_encoding_without_gzip(self) -> None:
        from starlette.requests import Request

        payload = {"items": [{"id": "1", "title": "A" * 2500}]}
        req_plain = Request({"type": "http", "method": "GET", "path": "/movies", "headers": []})
        resp_plain = api._catalogue_response(req_plain, payload)
        self.assertEqual(resp_plain.headers.get("vary"), "Accept-Encoding")
        self.assertIsNone(resp_plain.headers.get("content-encoding"))

        req_gzip = Request(
            {"type": "http", "method": "GET", "path": "/movies", "headers": [(b"accept-encoding", b"gzip")]}
        )
        resp_gzip = api._catalogue_response(req_gzip, payload)
        self.assertEqual(resp_gzip.headers.get("vary"), "Accept-Encoding")
        self.assertEqual(resp_gzip.headers.get("content-encoding"), "gzip")


if __name__ == "__main__":
    unittest.main()
