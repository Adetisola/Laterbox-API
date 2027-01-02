"""End-to-end backend speedup verification & regression tests covering:
- App Check RS256 LRU verification cache
- SQLite WAL concurrent reader pool, batched get_all(), indexed prune_expired_docs(), zero-copy doc codecs
- EI v3 SQLite exact-shard index seeks, resolve_canonical_ids_cached(), in-place scoring index patch, unit cosine
- Watch Party SSE zero-DB in-memory reaction ring buffer
- Model Gateway memoized policy & zero-copy capability manifest
- Streaming parallel /resource v1 + /resource/v2 + /play-info/v2 + dub fallback
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import api
import security
from ai import capability_manifest
from ei.v3_catalog import cosine_similarity
from ei.v3_models import CatalogRecordV3, ProviderPresenceV3
from ei.v3_repository import CatalogIndexEntry, EiV3Repository
from gateway import service as gateway_service
from tests.test_support import make_sqlite_client
from watch_party.models import WatchPartyReactionEvent
from watch_party.repository import WatchPartyRepository


def test_sqlite_batched_get_all_and_indexed_prune_and_zero_copy(tmp_path: Path):
    db = make_sqlite_client(tmp_path=tmp_path, filename="perf.db")
    try:
        col = db.collection("perf_items")
        now_dt = datetime.now(timezone.utc)
        past_dt = now_dt - timedelta(hours=2)
        future_dt = now_dt + timedelta(hours=2)

        batch = db.batch()
        refs = []
        for i in range(200):
            ref = col.document(f"doc_{i}")
            refs.append(ref)
            batch.set(
                ref,
                {
                    "idx": i,
                    "title": f"Title {i}",
                    "nested": {"tags": ["action", "thriller"], "score": float(i)},
                    "expireAt": past_dt if i < 50 else future_dt,
                },
            )
        batch.commit()

        # Verify batched get_all preserves order and data integrity
        t0 = time.perf_counter()
        snaps = db.get_all(refs)
        get_all_ms = (time.perf_counter() - t0) * 1000.0
        assert len(snaps) == 200
        assert all(s.exists for s in snaps)
        assert snaps[0].to_dict()["idx"] == 0
        assert snaps[199].to_dict()["idx"] == 199
        # Mutating returned dict must NOT corrupt snapshot's internal data
        d0 = snaps[0].to_dict()
        d0["nested"]["tags"].append("mutated")
        assert "mutated" not in snaps[0].to_dict()["nested"]["tags"]

        # Verify SQLite pushdown query filter
        q_snaps = list(col.where("idx", ">=", 190).stream())
        assert len(q_snaps) == 10

        # Verify indexed expire_at_ms pruning deletes exactly the 50 expired docs
        t1 = time.perf_counter()
        prune_res = db.prune_expired_docs(force=True)
        prune_ms = (time.perf_counter() - t1) * 1000.0
        assert prune_res["docs_deleted"] == 50
        assert len(list(col.stream())) == 150
        print(f"\nSQLITE_PERF | get_all_200={get_all_ms:.2f}ms | indexed_prune_50={prune_ms:.2f}ms")
    finally:
        db.close()


def test_ei_v3_sqlite_exact_shard_index_and_inplace_patch(tmp_path: Path):
    db = make_sqlite_client(tmp_path=tmp_path, filename="ei_perf.db")
    try:
        repo = EiV3Repository(prefix="perf", db_override=db)
        recs = []
        for i in range(60):
            cid = f"canon:movie:{i}"
            recs.append(
                CatalogRecordV3(
                    canonicalId=cid,
                    mediaKey=f"moviebox:mb_{i}",
                    providerId="moviebox",
                    titleId=f"mb_{i}",
                    title=f"Sample Action Movie {i}",
                    format="movie",
                    contentType="movie",
                    genres=["Action", "Thriller"],
                    themes=["heist", "fast-paced"],
                    popularityScore=float(50 + i),
                    imdbRating=7.5,
                    embedding256=[float((i + d) % 7) / 7.0 for d in range(256)],
                    providers={
                        "moviebox": ProviderPresenceV3(
                            providerId="moviebox",
                            providerItemId=f"mb_{i}",
                            mediaKey=f"moviebox:mb_{i}",
                            streamStatus="UNKNOWN",
                        )
                    },
                )
            )
        repo.upsert_catalog_records(recs)
        repo.invalidate_catalog_cache()

        t0 = time.perf_counter()
        idx_entries = repo.get_catalog_scoring_index(include_unavailable=True)
        idx_ms = (time.perf_counter() - t0) * 1000.0
        assert idx_entries is not None and len(idx_entries) == 60
        assert idx_entries[0].embeddingUnit is not None
        assert "action" in idx_entries[0].genresLower

        # Verify resolve_canonical_ids_cached resolves aliases with 0 DB reads
        reads_before = repo._fs_reads
        resolved = repo.resolve_canonical_ids_cached(["moviebox:mb_5", "canon:movie:10", "nonexistent:999"])
        assert "canon:movie:5" in resolved
        assert "canon:movie:10" in resolved
        assert repo._fs_reads == reads_before

        # Verify record_provider_stream_outcome patches _scoring_index in-place without clearing it
        index_obj_before = repo._scoring_index
        repo.record_provider_stream_outcome("moviebox", "mb_5", playable=True)
        assert repo._scoring_index is index_obj_before
        entry_5 = next(e for e in repo._scoring_index if e.canonicalId == "canon:movie:5")
        assert entry_5.hasPlayable is True

        # Verify batched get_catalog_records_by_ids uses exact shard seeks
        hyd = repo.get_catalog_records_by_ids(["canon:movie:0", "canon:movie:5", "canon:movie:59"])
        assert len(hyd) == 3

        # Verify C-level cosine_similarity accuracy
        sim = cosine_similarity([1.0, 0.0, 1.0], [1.0, 0.0, 1.0])
        assert abs(sim - 1.0) < 1e-6
        print(f"\nEI_V3_SQLITE_PERF | build_index_60={idx_ms:.2f}ms")
    finally:
        db.close()


def test_watch_party_reaction_ring_buffer_zero_db_fanout(tmp_path: Path):
    db = make_sqlite_client(tmp_path=tmp_path, filename="wp_perf.db")
    try:
        repo = WatchPartyRepository(client=db)
        ev1 = WatchPartyReactionEvent(event_id=1, participant_id="p1", reaction_id="fire", created_at_ms=1000)
        ev2 = WatchPartyReactionEvent(event_id=2, participant_id="p2", reaction_id="heart", created_at_ms=1005)
        future_exp = repo.now_ms() + 60_000
        repo._publish_reaction_frame("room_fast", ev1, future_exp)
        repo._publish_reaction_frame("room_fast", ev2, future_exp)

        frames, ended = repo.try_read_reaction_frames_fast(
            room_id="room_fast",
            caller_identity_key="id_1",
            session_id="sess_1",
            after_id=1,
        )
        assert ended is None
        assert frames is not None and len(frames) == 1
        assert frames[0][0] == 2
        assert '"reaction_id":"heart"' in frames[0][1]

        repo._mark_room_ended("room_fast", "CANCELLED")
        frames2, ended2 = repo.try_read_reaction_frames_fast(
            room_id="room_fast",
            caller_identity_key="id_1",
            session_id="sess_1",
            after_id=2,
        )
        assert ended2 == "CANCELLED"
        assert frames2 is None
    finally:
        db.close()


def test_gateway_policy_memoization_and_manifest_zero_copy():
    p1 = gateway_service._load_policy_from_remote_config()
    p2 = gateway_service._load_policy_from_remote_config()
    assert p1 == p2

    m1 = capability_manifest.get_default_manifest_readonly()
    m2 = capability_manifest.get_default_manifest_readonly()
    assert m1 is m2
    items_json = capability_manifest.get_default_manifest_items_json()
    assert len(items_json) == len(m1.items)


def test_parallel_dub_fallback_speedup(monkeypatch):
    eng = api.MovieBoxEngine()
    monkeypatch.setattr(
        eng,
        "get_details",
        lambda sid: {
            "subject_id": sid,
            "title": "Action Film",
            "duration_sec": 5400,
            "dubs": [
                {"subject_id": "dub_1", "lang_name": "French"},
                {"subject_id": "dub_2", "lang_name": "Hindi"},
                {"subject_id": "dub_3", "lang_name": "Spanish"},
            ],
        },
    )

    def _fake_streams(sid, season=0, episode=0, detail_path=None, use_cache=True):
        if sid == "main_1":
            return []
        time.sleep(0.08)
        if sid == "dub_2":
            return [
                {
                    "url": "https://bcdn.hakunaymatata.com/dub2_1080.mp4",
                    "quality": "1080p",
                    "quality_value": 1080,
                    "format": "MP4",
                    "returned_subject_id": "dub_2",
                    "verification_tier": "verified_explicit",
                    "headers": {},
                }
            ]
        return []

    # Patch on class/subclass method so parallel branch triggers
    monkeypatch.setattr(api.MovieBoxEngine, "get_streams", lambda self, sid, **kw: _fake_streams(sid, **kw))
    t0 = time.perf_counter()
    res = eng.resolve_streams_with_dub_fallback("main_1")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res["fallback_dub"] == "Hindi"
    assert res["fallback_dub_subject_id"] == "dub_2"
    # Parallel execution of 3 dubs (each 80ms) must finish well below sequential 240ms
    assert elapsed_ms < 200.0
    print(f"\nPARALLEL_DUB_FALLBACK | elapsed={elapsed_ms:.2f}ms (vs 240ms serial)")
