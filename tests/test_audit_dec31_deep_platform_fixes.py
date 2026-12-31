"""Regression tests for Dec 31 exhaustive line-by-line Laterbox-API audit fixes."""

from __future__ import annotations

import struct
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from config.models import ConfigPayload, MaintenanceConfig, SeasonalCategoryRule, TaskRouteSpec
from config.validation import compute_config_diff, validate_config_payload
from ei.v3_models import CatalogRecordV3, EiV3Event, UserUnderstandingProfileV3
from ei.v3_repository import EiV3Repository
from storage.sqlite_firestore import SqliteFirestoreClient


def test_ei_v3_ingest_events_persists_dirty_profile_to_sqlite():
    """Critical #1: ingest_events must not pre-populate _profiles_by_scope before save_profile()."""
    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="test_ei", db_override=db)
    scope = "account:user_dirty_persist"
    ev = EiV3Event(
        eventId="ev_persist_1",
        signalType="PLAYBACK_START",
        surfaceScope="MOVIES",
        mediaKey="moviebox:999",
        createdAtMs=1_760_000_000_000,
    )
    acc, _, _, _, prof = repo.ingest_events(scope, [ev])
    assert acc == ["ev_persist_1"]
    assert prof.dirty is True
    assert prof.dirtySignalCount == 1

    # Fresh repository reading from the same SQLite DB must observe the persisted dirty profile
    repo2 = EiV3Repository(prefix="test_ei", db_override=db)
    loaded = repo2.get_profile(scope)
    assert loaded is not None
    assert loaded.dirty is True
    assert loaded.dirtySignalCount == 1
    assert loaded.totalSignalsProcessed == 1


def test_ei_v3_catalog_list_length_clamping_and_corrupt_record_resilience():
    """Critical #2: oversized merged catalog arrays clamp to schema bounds and corrupt records don't abort shard load."""
    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="test_cat", db_override=db)

    rec1 = CatalogRecordV3(
        canonicalId="imdb:tt1234567",
        mediaKey="moviebox:101",
        title="Test Film",
        productionCountries=["US", "GB", "FR", "DE", "IT", "ES", "JP", "KR"],
        cinemaIndustryClusters=["HOLLYWOOD", "EUROPEAN_CINEMA", "KOREAN_CINEMA", "JAPANESE_CINEMA", "NOLLYWOOD", "BOLLYWOOD"],
        regionalOriginSources=["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"],
    )
    rec2 = CatalogRecordV3(
        canonicalId="imdb:tt1234567",
        mediaKey="moviebox:101",
        title="Test Film",
        productionCountries=["CA", "AU", "BR", "MX", "IN"],
        cinemaIndustryClusters=["ANIME", "TURKISH_DRAMA"],
        regionalOriginSources=["s9", "s10", "s11", "s12"],
    )
    merged = EiV3Repository._merge_catalog_records(rec1, rec2, "imdb:tt1234567", 1_760_000_000_000)
    assert len(merged.productionCountries) <= 8
    assert len(merged.cinemaIndustryClusters) <= 6
    assert len(merged.regionalOriginSources) <= 8

    # Validating a previously persisted oversized record must clamp rather than raise ValidationError
    oversized_dump = merged.model_dump(mode="json")
    oversized_dump["productionCountries"] = ["US", "GB", "FR", "DE", "IT", "ES", "JP", "KR", "CA", "AU"]
    oversized_dump["cinemaIndustryClusters"] = ["A", "B", "C", "D", "E", "F", "G", "H"]
    oversized_dump["regionalOriginSources"] = [f"src_{i}" for i in range(12)]
    parsed = CatalogRecordV3.model_validate(oversized_dump)
    assert len(parsed.productionCountries) == 8
    assert len(parsed.cinemaIndustryClusters) == 6
    assert len(parsed.regionalOriginSources) == 8

    # Persisting a corrupt record alongside a valid record must not abort _load_catalog_shards()
    from ei.v3_repository import _shard_id_for_media_key

    repo.upsert_catalog_records([merged])
    shard_id = _shard_id_for_media_key("imdb:tt1234567")
    db.collection(f"test_cat_ei_v3_catalog/{shard_id}/records").document("corrupt_doc").set(
        {"canonicalId": "corrupt_doc", "imdbRating": "NOT_A_FLOAT_AND_INVALID_SCHEMA", "releaseYear": "bad"}
    )
    repo2 = EiV3Repository(prefix="test_cat", db_override=db)
    shards = repo2._load_catalog_shards()
    assert "imdb:tt1234567" in shards[shard_id].records


def test_ei_v3_link_guest_migrates_profile_even_with_events():
    """High: link_guest_to_account_v3 must not let ingest_events mask an empty destination account profile."""
    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="test_link", db_override=db)
    guest_scope = "guest:g_1"
    acc_scope = "account:a_1"

    gprof = UserUnderstandingProfileV3(
        scopeKey=guest_scope,
        consentActive=True,
        summaryNarrative="Loves slow-burn sci-fi thrillers.",
        explicitPreferences={"genre:sci-fi": 2.0},
    )
    repo.save_profile(guest_scope, gprof)
    repo.ingest_events(
        guest_scope,
        [EiV3Event(eventId="ev_g1", signalType="PLAYBACK_START", surfaceScope="MOVIES", mediaKey="moviebox:55", createdAtMs=1_760_000_000_000)],
    )

    res = repo.link_guest_to_account_v3(guest_scope, acc_scope)
    assert res["movedEvents"] == 1
    assert res["profileMerged"] == 1
    migrated = repo.get_profile(acc_scope)
    assert migrated is not None
    assert migrated.summaryNarrative == "Loves slow-burn sci-fi thrillers."
    assert migrated.explicitPreferences.get("genre:sci-fi") == 2.0


def test_sqlite_firestore_preserves_literal_dotted_keys_nested_tx_and_queries():
    """High: SqliteFirestoreClient literal dotted keys, nested SAVEPOINTs, __name__, !=, bool vs int."""
    db = SqliteFirestoreClient(":memory:")

    # 1. Literal dotted keys preserved on set(merge=False), create(), and nested dicts
    db.collection("metrics").document("d1").set(
        {"appVersions": {"1.0.65": 10}, "hosts": {"api.laterbox.xyz": 5}},
        merge=False,
    )
    snap = db.collection("metrics").document("d1").get()
    assert snap.to_dict() == {"appVersions": {"1.0.65": 10}, "hosts": {"api.laterbox.xyz": 5}}

    # 2. Top-level dotted update still expands path, while nested dict values stay literal
    db.collection("metrics").document("d1").update({"meta.version": {"1.0.66": 1}})
    snap2 = db.collection("metrics").document("d1").get()
    assert snap2.to_dict()["meta"] == {"version": {"1.0.66": 1}}

    # 3. Nested document writes inside sql_transaction() succeed via SAVEPOINT without aborting outer tx
    with db.sql_transaction():
        db.collection("nested").document("n1").set({"k": 1})
        try:
            with db.sql_transaction():
                db.collection("nested").document("n2").set({"k": 2})
                raise RuntimeError("inner abort")
        except RuntimeError:
            pass
    assert db.collection("nested").document("n1").get().exists is True
    assert db.collection("nested").document("n2").get().exists is False

    # 4. __name__ filter, != missing-field exclusion, and bool vs int strictness
    db.collection("qtest").document("doc_int").set({"v": 1, "a": 2})
    db.collection("qtest").document("doc_bool").set({"v": True})
    assert [s.id for s in db.collection("qtest").where("__name__", "==", "doc_int").stream()] == ["doc_int"]
    assert [s.id for s in db.collection("qtest").where("a", "!=", 1).stream()] == ["doc_int"]
    assert [s.id for s in db.collection("qtest").where("v", "==", 1).stream()] == ["doc_int"]
    assert [s.id for s in db.collection("qtest").where("v", "==", True).stream()] == ["doc_bool"]


def test_config_task_route_model_id_and_seasonal_rules_validation_and_diff():
    """High/Medium: invalid model IDs rejected before publish; seasonalCategoryRules validated and diffed."""
    with pytest.raises(ValidationError):
        TaskRouteSpec(primaryModel="models/gemini-3.5-flash-lite")

    with pytest.raises(ValidationError):
        TaskRouteSpec(primaryModel="gemini-3.5-flash-lite", fallbackModels=["bad model!"])

    p1 = ConfigPayload()
    p2 = ConfigPayload(
        seasonalCategoryRules=[
            SeasonalCategoryRule(id="valentine", label="Valentine Picks", months=[2], keywords=["romance"])
        ]
    )
    diff = compute_config_diff(p1, p2)
    assert any("seasonalCategoryRules" in d for d in diff)

    _, errs = validate_config_payload(
        {
            "seasonalCategoryRules": [
                {"id": "bad", "label": "<script>alert(1)</script>", "months": [13], "keywords": ["ok"]}
            ]
        }
    )
    assert any("seasonalCategoryRules[0]" in e["field"] for e in errs)


def test_ai_manifest_ignores_scheduled_future_or_expired_maintenance():
    """High: scheduled future or expired maintenance must not disable AI capabilities."""
    from ai.capability_manifest import CapabilityAvailability, evaluate_capabilities

    future_start = (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat().replace("+00:00", "Z")
    future_end = (datetime.now(timezone.utc) + timedelta(hours=4)).isoformat().replace("+00:00", "Z")
    cfg = ConfigPayload(
        maintenance=MaintenanceConfig(
            enabled=True,
            mode="full",
            message="Planned maintenance later",
            starts_at=future_start,
            ends_at=future_end,
        )
    )
    evaluated = evaluate_capabilities(remote_config=cfg)
    movies_item = next(i for i in evaluated["capabilities"] if i["id"] == "movies.discovery_and_library")
    assert movies_item["status"] != CapabilityAvailability.DISABLED


def test_updates_axml_parser_finds_last_attribute_version_code():
    """High: _parse_axml_version_code must start at offset + hdr_size + attr_start (not offset + hdr_size)."""
    import updates

    # Build minimal valid AXML with 1 string ("manifest", "versionCode"), resource ID 0x0101021B,
    # and a START_ELEMENT chunk whose single attribute is versionCode=245.
    def _utf8_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return bytes([len(s), len(b)]) + b + b"\x00"

    s0, s1 = _utf8_str("manifest"), _utf8_str("versionCode")
    str_data = s0 + s1
    while len(str_data) % 4:
        str_data += b"\x00"
    offsets = struct.pack("<II", 0, len(s0))
    sp_hdr_size = 28
    strings_start = sp_hdr_size + len(offsets)
    sp_size = strings_start + len(str_data)
    sp_chunk = struct.pack("<HHIIIIII", 0x0001, sp_hdr_size, sp_size, 2, 0, 1 << 8, strings_start, 0) + offsets + str_data

    res_chunk = struct.pack("<HHI", 0x0180, 8, 16) + struct.pack("<II", 0, 0x0101021B)

    # ResXMLTree_node (16B) + ResXMLTree_attrExt (20B: ns, name, attrStart=20, attrSize=20, attrCount=1, id, class, style)
    # + 1 ResXMLTree_attribute (20B: ns, name=1, rawVal, size/0/type, data=245)
    attr_ext = struct.pack("<IIHHHHHH", 0xFFFFFFFF, 0, 20, 20, 1, 0, 0, 0)
    attr0 = struct.pack("<IIIHBBi", 0xFFFFFFFF, 1, 0xFFFFFFFF, 8, 0, 0x10, 245)
    se_chunk = struct.pack("<HHIII", 0x0102, 16, 16 + len(attr_ext) + len(attr0), 1, 0xFFFFFFFF) + attr_ext + attr0

    body = sp_chunk + res_chunk + se_chunk
    axml = struct.pack("<HHI", 0x0003, 8, 8 + len(body)) + body
    assert updates._parse_axml_version_code(axml) == 245


def test_metadata_enrichment_rejects_imdb_path_injection():
    """High: resolve_tmdb_origin_metadata must validate imdb_id via normalize_imdb_id."""
    import metadata_enrichment

    called_urls: List[str] = []

    class _FakeResp:
        status_code = 200
        content = b"{}"
        def json(self):
            return {}

    class _FakeClient:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def get(self, url, **kwargs):
            called_urls.append(url)
            return _FakeResp()

    orig_key = metadata_enrichment.os.environ.get("TMDB_API_KEY")
    metadata_enrichment.os.environ["TMDB_API_KEY"] = "test_key_123"
    try:
        metadata_enrichment.resolve_tmdb_origin_metadata(
            title="",
            imdb_id="../configuration?api_key=leak",
            http_client_factory=lambda: _FakeClient(),
        )
    finally:
        if orig_key is None:
            metadata_enrichment.os.environ.pop("TMDB_API_KEY", None)
        else:
            metadata_enrichment.os.environ["TMDB_API_KEY"] = orig_key

    assert called_urls == []


def test_api_telemetry_route_normalization_redacts_watch_party_tokens():
    """Medium: _normalize_telemetry_route must redact Watch Party invite tokens and dynamic IDs."""
    import api

    assert (
        api._normalize_telemetry_route("/watch-party/v1/rooms/secretToken123456/reactions/stream")
        == "/watch-party/v1/rooms/{invite_token}/reactions/stream"
    )
    assert api._normalize_telemetry_route("/detail/123456789") == "/detail/{id}"
    assert api._normalize_telemetry_route("/share/v1/watch-party/tok999") == "/share/v1/watch-party/{invite_token}"


def test_api_validate_stream_identity_does_not_promote_uncorroborated_dub():
    """Medium: dub fallback without explicit subject/episode match must stay request_scoped."""
    import api

    ok, tier, reason, _ = api._validate_stream_identity(
        item={},
        response_data={},
        expected_subject_id="100",
        expected_season=0,
        expected_episode=0,
        expected_title="Inception",
        is_dub_fallback=True,
    )
    assert ok is True
    assert reason is None
    assert tier == "request_scoped"


def test_segments_transient_empty_not_negative_cached_and_confirmed_absent_reconciled():
    """High/Medium: transient provider failure with empty results is not cached; accepted types excluded from confirmedAbsent."""
    from segments.models import SegmentMarker, SegmentProvider, SegmentType
    from segments.providers import ProviderFetchResult, ProviderTransientError
    from segments.resolver import _segment_cache, reset_segment_resolver_state, resolve_segments_for_title

    reset_segment_resolver_state()
    calls = {"n": 0}

    def _failing_introdb(**kwargs):
        calls["n"] += 1
        raise ProviderTransientError("introdb 503")

    res1 = resolve_segments_for_title(
        subject_id="sub_err_1",
        season=1,
        episode=1,
        imdb_id_override="tt1111111",
        introdb_fetcher=_failing_introdb,
        provider_flags_override=(True, False),
        use_cache=True,
    )
    assert res1.segments == []
    assert getattr(res1, "_had_transient_error", False) is True
    # Transient empty failure must NOT be written to negative cache
    assert len(_segment_cache) == 0
    reset_segment_resolver_state()

    # Contradictory confirmedAbsent vs accepted segment reconciled
    def _introdb_absent(**kwargs):
        return ProviderFetchResult(provider=SegmentProvider.INTRODB, markers=[], confirmed_absent=[SegmentType.INTRO])

    def _skipdb_present(**kwargs):
        return ProviderFetchResult(
            provider=SegmentProvider.SKIPDB,
            markers=[
                SegmentMarker(
                    segmentType=SegmentType.INTRO,
                    startMs=10_000,
                    endMs=60_000,
                    confidence=0.92,
                    source=SegmentProvider.SKIPDB,
                    canonicalContentId="mb:sub_rec:s01e01",
                )
            ],
            confirmed_absent=[],
        )

    res2 = resolve_segments_for_title(
        subject_id="sub_rec",
        season=1,
        episode=1,
        imdb_id_override="tt2222222",
        introdb_fetcher=_introdb_absent,
        skipdb_fetcher=_skipdb_present,
        provider_flags_override=(True, True),
        use_cache=False,
    )
    assert any(m.segmentType == SegmentType.INTRO for m in res2.segments)
    assert SegmentType.INTRO not in res2.confirmedAbsent


def test_watch_cohort_meta_sqlite_reads_all_rows_and_stamps_last_active_at_ms(tmp_path, monkeypatch):
    """Medium: SQLite _watch_cohort_meta must not silently truncate at 5000 docs and must stamp lastActiveAtMs."""
    from analytics.models import AnalyticsEventInput
    from analytics.repository import FirestoreAnalyticsRepository, _hash_install_id
    from storage.sqlite_firestore import SqliteFirestoreClient

    db_path = tmp_path / "cohort_meta_test.db"
    db = SqliteFirestoreClient(str(db_path))
    monkeypatch.setenv("LATERBOX_STORAGE_BACKEND", "sqlite")
    repo = FirestoreAnalyticsRepository(prefix="test_an")

    # Write a legacy doc (no lastActiveAtMs) AND an ingested event doc (stamps lastActiveAtMs),
    # verifying both load without hitting a 5000-row cap via stream() rather than _bounded_stream(..., 5000).
    legacy_ih = "legacy_install_hash_0001"
    db.collection("test_an_watch_cohort_meta").document(legacy_ih).set(
        {"activeDays": ["2026-12-20"], "experimentId": "exp_legacy", "experimentArm": "control"}
    )
    now_ms = 1_798_675_000_000
    ev = AnalyticsEventInput(
        eventId="ev_cohort_meta_1",
        sessionId="sess_cohort_meta_1",
        eventType="watch_session_started",
        installId="inst_active_1",
        versionName="1.0.65",
        versionCode=65,
        timestampMs=now_ms,
        localDay="2026-12-30",
        experimentId="exp_live",
        experimentArm="treatment",
    )
    repo._persist_watch_retention_rollups(db, [(ev, now_ms)], now_ms)

    active_ih = _hash_install_id("inst_active_1")
    active_doc = db.collection("test_an_watch_cohort_meta").document(active_ih).get().to_dict()
    assert active_doc is not None
    assert active_doc["lastActiveAtMs"] == now_ms
    assert "2026-12-30" in active_doc["activeDays"]

    # Ensure _load_watch_retention_data does NOT call _bounded_stream(..., 5000) on SQLite
    bounded_called = {"called": False}

    def _fail_if_bounded(*args, **kwargs):
        bounded_called["called"] = True
        raise AssertionError("SQLite _watch_cohort_meta read must not use 5000-doc cap")

    monkeypatch.setattr(repo, "_bounded_stream", _fail_if_bounded)
    # Seed legacy cohort row so _load_watch_retention_data merges its legacy meta doc too
    db._conn.execute(
        "INSERT OR REPLACE INTO lb_watch_install_cohorts(install_hash, install_day, last_active_day, updated_at_ms) VALUES (?, ?, ?, ?)",
        (legacy_ih, "2026-12-20", "2026-12-20", now_ms),
    )
    db._conn.commit()
    loaded = repo._load_watch_retention_data(db, days=30, now_ms=now_ms)
    assert bounded_called["called"] is False
    by_ih = {row["installHash"]: row for row in loaded["coh_rows"]}
    assert by_ih[legacy_ih]["experimentId"] == "exp_legacy"
    assert by_ih[active_ih]["experimentId"] == "exp_live"
    db.close()


# ---------------------------------------------------------------------------
# Pass 1 Review Fixes (PR #16) Regression Tests
# ---------------------------------------------------------------------------


def test_ei_v3_link_guest_migrates_all_401_plus_feedback_and_refuses_delete_on_error(monkeypatch):
    """Finding #1: paginate ALL guest feedback (>400) and never delete source data if migration fails."""
    from ei.repository import EiPersistenceError
    from ei.v3_models import FeedbackEventV3

    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="test_fb_link", db_override=db)
    guest_scope = "guest:g_fb_many"
    acc_scope = "account:a_fb_many"

    now_ms = 1_760_000_000_000
    fb_items = [
        FeedbackEventV3(
            feedbackId=f"fb_{i:04d}",
            recommendationId=f"rec_{i:04d}",
            action="impression",
            strategy="hybrid",
            mediaKey=f"moviebox:{i}",
            createdAtMs=now_ms + i,
        )
        for i in range(405)
    ]
    repo.ingest_feedback(guest_scope, fb_items[:300])
    repo.ingest_feedback(guest_scope, fb_items[300:])

    # Verify failure during feedback read refuses to delete guest data
    orig_stream = repo._stream_all_subcollection_snaps

    def _fail_on_fb(col, **kwargs):
        col_path = getattr(col, "_collection_path", "") or getattr(col, "_path", "")
        if "feedback" in col_path:
            raise RuntimeError("simulated feedback read failure")
        return orig_stream(col, **kwargs)

    monkeypatch.setattr(repo, "_stream_all_subcollection_snaps", _fail_on_fb)
    with pytest.raises(EiPersistenceError):
        repo.link_guest_to_account_v3(guest_scope, acc_scope)
    assert len(list(repo._feedback_col(db, guest_scope).stream())) == 405

    # Now allow full migration and verify ALL 405 feedback records move and guest is deleted
    monkeypatch.setattr(repo, "_stream_all_subcollection_snaps", orig_stream)
    res = repo.link_guest_to_account_v3(guest_scope, acc_scope)
    assert res["movedFeedback"] == 405
    assert len(list(repo._feedback_col(db, acc_scope).stream())) == 405
    assert len(list(repo._feedback_col(db, guest_scope).stream())) == 0


def test_ei_account_data_delete_v2_v3_single_cleanup_and_503_on_partial(monkeypatch):
    """Finding #2: single authoritative cleanup, v3-only purge returns deleted=True, PARTIAL returns 503."""
    from fastapi.testclient import TestClient

    import api
    import ei.routes as ei_routes
    import ei.v3_repository as ei_v3_repo_mod
    import ei.v3_routes as ei_v3_routes_mod
    from ei.repository import get_ei_repository
    from ei.v3_models import AccountDataDeletionStatusV3

    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "0")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "0")
    monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
    monkeypatch.delenv("FIREBASE_PROJECT_NUMBER", raising=False)

    legacy_calls = {"n": 0}
    orig_v2_del = get_ei_repository().delete_scope_data

    def _counted_v2_del(scope_key: str) -> bool:
        legacy_calls["n"] += 1
        return False  # Simulate v3-only user with zero legacy v2 data

    monkeypatch.setattr(get_ei_repository(), "delete_scope_data", _counted_v2_del)
    monkeypatch.setattr(ei_routes.security, "resolve_ei_identity", lambda req: type("Id", (), {"scope_key": "account:u_del"})())

    db = SqliteFirestoreClient(":memory:")
    v3_repo = EiV3Repository(prefix="test_del", db_override=db)
    monkeypatch.setattr(ei_v3_repo_mod, "get_ei_v3_repository", lambda: v3_repo)
    monkeypatch.setattr(ei_v3_routes_mod, "get_ei_v3_repository", lambda: v3_repo)
    client = TestClient(api.app)

    r_v2 = client.delete("/ei/v2/account/data")
    assert r_v2.status_code == 200
    assert r_v2.json()["deleted"] is True
    assert r_v2.json()["v3Status"] == "COMPLETED"
    assert legacy_calls["n"] == 1  # Never called twice

    # Simulate PARTIAL status from v3 delete_account_data
    partial_status = AccountDataDeletionStatusV3(
        deletionId="del_partial",
        scopeKey="account:u_del",
        status="PARTIAL",
        completedAtMs=1_760_000_000_000,
    )
    monkeypatch.setattr(v3_repo, "delete_account_data", lambda scope: partial_status)
    assert client.delete("/ei/v2/account/data").status_code == 503
    assert client.delete("/ei/v3/account/data").status_code == 503
    monkeypatch.setattr(get_ei_repository(), "delete_scope_data", orig_v2_del)


def test_traffic_store_shutdown_respects_shared_sqlite_lease(tmp_path, monkeypatch):
    """Finding #3: force/shutdown cloud flush must still respect the shared SQLite lease."""
    from traffic.store import TrafficStore

    db_path = tmp_path / "traffic_lease.db"
    monkeypatch.setenv("LATERBOX_TRAFFIC_DB_PATH", str(db_path))
    monkeypatch.setenv("LATERBOX_TRAFFIC_FIRESTORE_ENABLED", "1")
    monkeypatch.setenv("LATERBOX_STORAGE_BACKEND", "firestore")

    store = TrafficStore(db_path=str(db_path), enable_background_thread=False)
    store.record_request(method="GET", path="/home", status_code=200, latency_ms=10.0)
    store.flush_local()

    # Simulate another worker holding an active lease
    conn = store._connect()
    try:
        conn.execute(
            "INSERT OR REPLACE INTO traffic_lease (name, owner_id, expires_at_ms) VALUES (?, ?, ?)",
            (f"cloud_flush:{store._env}", "other_worker", store._clock_ms() + 60_000),
        )
    finally:
        conn.close()

    fs_called = {"n": 0}
    monkeypatch.setattr(store, "_get_firestore_db", lambda: fs_called.__setitem__("n", fs_called["n"] + 1) or None)
    # Shorten monotonic deadline check so test completes immediately
    mono_calls = {"n": 0}
    orig_mono = time.monotonic

    def _fast_mono():
        mono_calls["n"] += 1
        return orig_mono() + (10.0 if mono_calls["n"] > 2 else 0.0)

    monkeypatch.setattr("traffic.store.time.monotonic", _fast_mono)
    monkeypatch.setattr("traffic.store.time.sleep", lambda s: None)

    assert store.flush_cloud_if_leader(force=True) is False
    assert fs_called["n"] == 0


def test_ei_v3_link_guest_preserves_concurrently_created_account_profile(monkeypatch):
    """Finding #4: transactional guest profile merge must not clobber a concurrent account profile."""
    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="test_conc_link", db_override=db)
    guest_scope = "guest:g_conc"
    acc_scope = "account:a_conc"

    repo.save_profile(
        guest_scope,
        UserUnderstandingProfileV3(
            scopeKey=guest_scope,
            summaryNarrative="Guest loves action movies.",
            explicitPreferences={"genre:action": 2.0, "genre:sci-fi": 1.5},
        ),
    )
    repo.ingest_events(
        guest_scope,
        [EiV3Event(eventId="ev_c1", signalType="PLAYBACK_START", surfaceScope="MOVIES", mediaKey="moviebox:77", createdAtMs=1_760_000_000_000)],
    )

    orig_ingest = repo.ingest_events

    def _ingest_then_concurrent_profile(scope, events):
        res = orig_ingest(scope, events)
        if scope == acc_scope:
            # Simulate a concurrent worker synthesizing an account profile mid-migration
            repo.save_profile(
                acc_scope,
                UserUnderstandingProfileV3(
                    scopeKey=acc_scope,
                    summaryNarrative="Account loves historical dramas.",
                    explicitPreferences={"genre:drama": 3.0, "genre:action": 0.5},
                    lastSynthesizedAtMs=1_760_000_000_500,
                    synthesizedByModel="gemini-test",
                ),
                force_persist=True,
            )
        return res

    monkeypatch.setattr(repo, "ingest_events", _ingest_then_concurrent_profile)
    repo.link_guest_to_account_v3(guest_scope, acc_scope)

    final_prof = repo.get_profile(acc_scope)
    assert final_prof is not None
    assert final_prof.summaryNarrative == "Account loves historical dramas."
    assert final_prof.explicitPreferences["genre:drama"] == 3.0
    assert final_prof.explicitPreferences["genre:action"] == 0.5  # Existing key preserved
    assert final_prof.explicitPreferences["genre:sci-fi"] == 1.5  # Missing guest key merged


def test_ei_v3_cross_worker_catalog_tx_merges_without_overwriting_fields():
    """Finding #5: separate repo instances sharing SQLite merge catalog updates transactionally."""
    from ei.v3_models import ProviderPresenceV3

    db = SqliteFirestoreClient(":memory:")
    worker_a = EiV3Repository(prefix="test_cat_tx", db_override=db)
    worker_b = EiV3Repository(prefix="test_cat_tx", db_override=db)

    base = CatalogRecordV3(
        canonicalId="imdb:tt9999999",
        mediaKey="moviebox:9999",
        providerId="moviebox",
        titleId="9999",
        title="Original Title",
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="9999",
                mediaKey="moviebox:9999",
                streamStatus="UNKNOWN",
            )
        },
    )
    worker_a.upsert_catalog_records([base])
    # Warm worker_b cache with stale record
    assert worker_b.resolve_catalog_record("moviebox:9999") is not None

    # Worker A enriches synopsis & hydrationStatus
    enriched = base.model_copy(
        deep=True,
        update={
            "synopsis": "A rich verified synopsis written concurrently by worker A.",
            "hydrationStatus": "COMPLETE",
        },
    )
    worker_a.upsert_catalog_records([enriched])

    # Worker B records PLAYABLE stream outcome using its stale cached copy
    worker_b.record_provider_stream_outcome("moviebox", "9999", playable=True)

    # Fresh reader must see BOTH worker A's synopsis/hydration AND worker B's PLAYABLE status
    reader = EiV3Repository(prefix="test_cat_tx", db_override=db)
    durable = reader.resolve_catalog_record("moviebox:9999")
    assert durable is not None
    assert durable.synopsis == "A rich verified synopsis written concurrently by worker A."
    assert durable.hydrationStatus == "COMPLETE"
    assert durable.providers["moviebox"].streamStatus == "PLAYABLE"


def test_sqlite_firestore_set_merge_preserves_dotted_keys_and_update_replaces_maps():
    """Finding #6: set(merge=True) preserves literal dotted keys; update() replaces maps & expands dotted paths."""
    db = SqliteFirestoreClient(":memory:")
    ref = db.collection("sem").document("d1")
    ref.set({"a": {"old": 1, "keep": 2}, "c": {"keep": 10}}, merge=False)

    # set(merge=True) must NOT split dotted keys
    ref.set({"api.laterbox.xyz": 42, "nested": {"1.0.65": 7}}, merge=True)
    snap = ref.get().to_dict()
    assert snap["api.laterbox.xyz"] == 42
    assert "api" not in snap
    assert snap["nested"] == {"1.0.65": 7}

    # update({"a": {"b": 3}}) replaces map `a`, removing stale siblings
    ref.update({"a": {"b": 3}, "c.d": 4})
    snap2 = ref.get().to_dict()
    assert snap2["a"] == {"b": 3}
    assert snap2["c"] == {"keep": 10, "d": 4}


def test_sqlite_firestore_rolls_back_and_restores_depth_on_base_exception():
    """Finding #7: BaseException rolls back SQLite tx and resets thread-local depth."""
    class _CustomAbort(BaseException):
        pass

    db = SqliteFirestoreClient(":memory:")
    with pytest.raises(_CustomAbort):
        with db.sql_transaction():
            db.collection("txbase").document("d1").set({"ok": True})
            raise _CustomAbort("boom")

    assert db.collection("txbase").document("d1").get().exists is False
    assert getattr(db._tx_local, "depth", 0) == 0

    # Subsequent write succeeds cleanly
    db.collection("txbase").document("d2").set({"ok": True})
    assert db.collection("txbase").document("d2").get().exists is True


def test_api_episode_sizes_does_not_cache_partial_upstream_failure(monkeypatch):
    """Finding #8: episode HTTP 503 marks had_sizes_error_or_timeout so partial results are not cached."""
    import api

    eng = api.MovieBoxEngine()

    def _fake_streams(subject_id, season=0, episode=0, detail_path=None, use_cache=True):
        if episode == 2:
            raise HTTPException(status_code=503, detail="upstream error")
        return [{"quality_value": 720, "size_mb": 250.0, "size_bytes": 262_144_000, "format": "MP4"}]

    monkeypatch.setattr(eng, "get_streams", _fake_streams)
    monkeypatch.setattr(eng, "_sizes_executor", None, raising=False)
    monkeypatch.setattr(eng, "_shared_executor", None, raising=False)

    res = eng.get_season_episode_sizes(subject_id="s_503", season=1, episodes=[1, 2], detail_path="")
    assert res["available_qualities"] == [720]
    assert ("s_503", 1, (1, 2)) not in eng._sizes_cache


def test_config_sse_stream_backs_off_on_refresh_failure_and_emits_keepalive(monkeypatch):
    """Finding #9: transient refresh failures back off and still emit SSE keepalives."""
    import asyncio
    from config import service as cfg_service

    calls = {"n": 0}

    def _failing_get_published_cached(force_refresh=False, ttl_override_sec=None):
        calls["n"] += 1
        raise RuntimeError("transient firestore error")

    monkeypatch.setattr(cfg_service, "get_published_cached", _failing_get_published_cached)
    monkeypatch.setattr(cfg_service, "_sync_cross_worker_stamp_locked", lambda allow_with_override=False: True)
    monkeypatch.setattr(cfg_service, "_last_seen_stamp_revision", 99)

    fake_clock = {"t": 0.0}

    def _fake_mono():
        fake_clock["t"] += 25.0 if calls["n"] >= 1 else 0.0
        return fake_clock["t"]

    async def _run():
        events: List[str] = []
        orig_mono = cfg_service.time.monotonic
        cfg_service.time.monotonic = _fake_mono
        try:
            async for chunk in cfg_service.stream_published_config_events(
                last_known_revision=1,
                max_duration_sec=120.0,
                poll_interval_sec=0.1,
            ):
                events.append(chunk)
                if len(events) >= 2:
                    break
        finally:
            cfg_service.time.monotonic = orig_mono
        return events

    events = asyncio.run(_run())
    assert any(": keepalive" in e for e in events)
    # Initial call failed + 1 retry max before keepalive emitted
    assert calls["n"] <= 3


def test_ai_orchestrator_truncated_actions_falls_back_to_next_model(monkeypatch):
    """Finding #10: truncated [ACTIONS] block with no validated action falls back to next model."""
    import asyncio
    import ai.orchestrator as orch
    from ai.orchestrator import ChatStreamRequest, ChatTurnInput

    model_calls: List[str] = []

    class _FakeResp:
        def __init__(self, lines: List[str]):
            self.status_code = 200
            self.headers = {}
            self._lines = lines

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def aiter_lines(self):
            for ln in self._lines:
                yield ln

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def stream(self, method, url, json=None, **kw):
            model_name = url.split("/models/")[1].split(":")[0]
            model_calls.append(model_name)
            if len(model_calls) == 1:
                return _FakeResp([
                    'data: {"candidates":[{"content":{"parts":[{"text":"[ACTIONS]\\n[{\\"type\\":\\"OPEN_"}]},"finishReason":"MAX_TOKENS"}]}'
                ])
            return _FakeResp([
                'data: {"candidates":[{"content":{"parts":[{"text":"Fallback reply ok"}]},"finishReason":"STOP"}]}'
            ])

    class _FakeGw:
        def get_policy(self):
            route = type("R", (), {"primaryModel": "model-primary", "fallbackModels": ["model-fallback"]})()
            return type(
                "P",
                (),
                {
                    "assistantEnabled": True,
                    "globalPaused": False,
                    "pausedReason": "",
                    "disabledModels": [],
                    "taskRoutes": {"assistant_reasoning": route},
                },
            )()

        def _is_circuit_open(self, model):
            return False

        def is_project_quota_blocked(self):
            return False

        def record_external_call(self, **kw):
            pass

    import gateway as gateway_mod

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(orch, "FALLBACK_GEMINI_CHAT_MODELS", ())
    monkeypatch.setattr(gateway_mod, "get_model_gateway", lambda: _FakeGw())
    monkeypatch.setattr(
        orch,
        "_get_httpx",
        lambda: type(
            "HX",
            (),
            {
                "AsyncClient": _FakeClient,
                "Timeout": lambda *a, **kw: None,
                "TimeoutException": TimeoutError,
                "HTTPError": RuntimeError,
            },
        ),
    )

    async def _run():
        out = []
        req = ChatStreamRequest(
            messages=[ChatTurnInput(role="user", text="Recommend a movie")],
            conversationId="conv_trunc",
            enableWebSearch=False,
        )
        async for ev in orch.stream_chat_events(req, scope_key="account:u_trunc"):
            out.append(ev)
        return out

    events = asyncio.run(_run())
    joined = "".join(events)
    assert model_calls == ["model-primary", "model-fallback"]
    assert "Fallback reply ok" in joined
    assert "EMPTY_RESPONSE" not in joined


def test_api_native_v4_late_response_does_not_restore_retired_token():
    """Finding #11: stale visitor generation cannot overwrite rotated _native_v4_token."""
    import api

    eng = api.MovieBoxEngine()
    eng._native_v4_token = "tok_gen_1"
    eng._native_v4_generation = 1
    stale_gen = eng._native_v4_generation

    # Rotate to generation 2
    eng._native_v4_generation = 2
    eng._native_v4_token = "tok_gen_2"

    # Late response from generation 1 must be ignored
    eng._absorb_v4_x_user({"x-user": '{"token": "tok_gen_1_stale"}'}, expected_generation=stale_gen)
    assert eng._native_v4_token == "tok_gen_2"

    # Current generation response is accepted
    eng._absorb_v4_x_user({"x-user": '{"token": "tok_gen_2_fresh"}'}, expected_generation=2)
    assert eng._native_v4_token == "tok_gen_2_fresh"


def test_segments_partial_provider_outage_marked_degraded_and_not_cached():
    """Finding #12: partial provider outage keeps _had_transient_error=True and uses short degraded TTL (never 1h)."""
    from segments.models import SegmentMarker, SegmentProvider, SegmentType
    from segments.providers import ProviderFetchResult, ProviderTransientError
    from segments.resolver import (
        _DEGRADED_CACHE_TTL_SEC,
        _segment_cache,
        reset_segment_resolver_state,
        resolve_segments_for_title,
    )

    reset_segment_resolver_state()

    def _fail_introdb(**kwargs):
        raise ProviderTransientError("introdb 503")

    def _ok_skipdb(**kwargs):
        return ProviderFetchResult(
            provider=SegmentProvider.SKIPDB,
            markers=[
                SegmentMarker(
                    segmentType=SegmentType.INTRO,
                    startMs=10_000,
                    endMs=60_000,
                    confidence=0.9,
                    source=SegmentProvider.SKIPDB,
                    canonicalContentId="mb:sub_part:s01e01",
                )
            ],
        )

    before = time.monotonic()
    res = resolve_segments_for_title(
        subject_id="sub_part",
        season=1,
        episode=1,
        imdb_id_override="tt3333333",
        introdb_fetcher=_fail_introdb,
        skipdb_fetcher=_ok_skipdb,
        provider_flags_override=(True, True),
        use_cache=True,
    )
    assert len(res.segments) == 1
    assert getattr(res, "_had_transient_error", False) is True
    assert len(_segment_cache) == 1
    expires_at, cached_obj = next(iter(_segment_cache.values()))
    assert (expires_at - before) <= _DEGRADED_CACHE_TTL_SEC + 5.0
    assert getattr(cached_obj, "_had_transient_error", False) is True

    # stream_marker_fetcher error with empty result also marks degraded and skips cache entirely
    reset_segment_resolver_state()

    def _boom_markers(sid, se, ep):
        raise RuntimeError("marker fetch failed")

    res2 = resolve_segments_for_title(
        subject_id="sub_mk_err",
        season=1,
        episode=1,
        imdb_id_override="tt4444444",
        stream_marker_fetcher=_boom_markers,
        introdb_fetcher=lambda **kw: ProviderFetchResult(provider=SegmentProvider.INTRODB, markers=[], confirmed_absent=[]),
        provider_flags_override=(True, False),
        use_cache=True,
    )
    assert getattr(res2, "_had_transient_error", False) is True
    assert len(_segment_cache) == 0


def test_updates_apk_range_probe_streams_validates_206_and_caps_inflate(monkeypatch):
    """Finding #13: _read_apk_range_bytes rejects non-206 and bad Content-Range without reading body."""
    import updates

    read_called = {"n": 0}

    class _StreamResp:
        def __init__(self, status_code: int, headers: Dict[str, str]):
            self.status_code = status_code
            self.headers = headers

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def iter_bytes(self):
            read_called["n"] += 1
            yield b"should-not-be-read"

    class _FakeClient:
        def __init__(self, status_code, headers):
            self._status_code = status_code
            self._headers = headers

        def stream(self, method, url, headers=None):
            return _StreamResp(self._status_code, self._headers)

    assert updates._read_apk_range_bytes(_FakeClient(200, {}), "https://example/apk", 0, 10, max_bytes=16) is None
    assert read_called["n"] == 0

    assert (
        updates._read_apk_range_bytes(
            _FakeClient(206, {"Content-Range": "bytes 5-10/100"}),
            "https://example/apk",
            0,
            10,
            max_bytes=16,
        )
        is None
    )
    assert read_called["n"] == 0


def test_analytics_watch_cohort_meta_last_active_at_ms_monotonic(tmp_path, monkeypatch):
    """Finding #14: late analytics event must not move lastActiveAtMs backward."""
    from analytics.models import AnalyticsEventInput
    from analytics.repository import FirestoreAnalyticsRepository, _hash_install_id

    db_path = tmp_path / "cohort_mono.db"
    db = SqliteFirestoreClient(str(db_path))
    monkeypatch.setenv("LATERBOX_STORAGE_BACKEND", "sqlite")
    monkeypatch.setattr("analytics.repository._get_fb_firestore", lambda: None)
    repo = FirestoreAnalyticsRepository(prefix="test_mono")

    t_today = 1_798_700_000_000
    t_yesterday = t_today - 86_400_000
    ev_new = AnalyticsEventInput(
        eventId="ev_mono_new_1",
        sessionId="sess_mono_1",
        eventType="watch_session_started",
        installId="inst_mono",
        versionName="1.0.65",
        versionCode=65,
        timestampMs=t_today,
        localDay="2026-12-31",
    )
    ev_old = AnalyticsEventInput(
        eventId="ev_mono_old_2",
        sessionId="sess_mono_2",
        eventType="watch_session_started",
        installId="inst_mono",
        versionName="1.0.65",
        versionCode=65,
        timestampMs=t_yesterday,
        localDay="2026-12-30",
    )
    repo._persist_watch_retention_rollups(db, [(ev_new, t_today)], t_today)
    repo._persist_watch_retention_rollups(db, [(ev_old, t_yesterday)], t_today)

    doc = db.collection("test_mono_watch_cohort_meta").document(_hash_install_id("inst_mono")).get().to_dict()
    assert doc is not None
    assert doc["lastActiveAtMs"] == t_today
    assert doc["activeDays"] == ["2026-12-30", "2026-12-31"]
    db.close()


def test_security_malformed_jwks_returns_503_not_401(monkeypatch):
    """Finding #15: malformed JWKS payload raises JwksUnavailableError and returns HTTP 503."""
    from fastapi.testclient import TestClient

    import api
    import security

    security.reset_jwks_cache()
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "936855916350")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "1")

    class _BadJsonResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"not_keys": "bad"}

    class _BadClient:
        is_closed = False

        def get(self, url):
            return _BadJsonResp()

    monkeypatch.setattr(security, "_get_jwks_http_client", lambda: _BadClient())
    with pytest.raises(security.JwksUnavailableError):
        security._fetch_appcheck_jwks()

    import jwt as pyjwt
    from cryptography.hazmat.primitives.asymmetric import rsa

    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    tok = pyjwt.encode(
        {"sub": "app", "iss": "https://firebaseappcheck.googleapis.com/936855916350", "aud": "projects/936855916350", "iat": int(time.time()), "exp": int(time.time()) + 300},
        priv,
        algorithm="RS256",
        headers={"kid": "k1"},
    )
    client = TestClient(api.app)
    resp = client.get("/home", headers={"X-Firebase-AppCheck": tok})
    assert resp.status_code == 503


@pytest.mark.parametrize("playable", [True, False])
def test_catalog_upgrade_merges_live_weak_record_before_deletion(playable):
    from ei.v3_models import ProviderPresenceV3
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    upgrading = EiV3Repository(prefix="upgrade_catalog", db_override=db)
    playback = EiV3Repository(prefix="upgrade_catalog", db_override=db)
    weak = CatalogRecordV3(
        canonicalId="moviebox:101", mediaKey="moviebox:101", providerId="moviebox",
        titleId="101", title="Upgrade Me", metadataVersion="weak",
        providers={"moviebox": ProviderPresenceV3(
            providerId="moviebox", providerItemId="101", mediaKey="moviebox:101",
            lastVerifiedAtMs=1, detailPath="/old-detail",
        )},
    )
    upgrading.upsert_catalog_records([weak])
    updated_presence = weak.providers["moviebox"].model_copy(update={
        "detailPath": "/new-detail", "lastVerifiedAtMs": 2,
    })
    playback.upsert_catalog_records([weak.model_copy(update={"providers": {"moviebox": updated_presence}})])
    playback_record = playback.record_provider_stream_outcome(
        "moviebox", "101", playable=playable, failure_category="" if playable else "empty_streams",
    )
    expected_presence = playback_record.providers["moviebox"]
    intermediate = weak.model_copy(update={"canonicalId": "tmdb:101", "tmdbId": "101"})
    upgraded = weak.model_copy(update={
        "canonicalId": "imdb:tt1000101", "imdbId": "tt1000101", "metadataVersion": "canonical",
    })
    upgrading.upsert_catalog_records([intermediate, upgraded])

    weak_ref = upgrading._catalog_record_doc(db, _shard_id_for_media_key(weak.canonicalId), weak.canonicalId)
    assert not weak_ref.get().exists
    reader = EiV3Repository(prefix="upgrade_catalog", db_override=db)
    final = reader.resolve_catalog_record(weak.mediaKey)
    assert final is not None
    assert final.canonicalId == upgraded.canonicalId
    assert final.metadataVersion == "canonical"
    assert final.tmdbId == "101"
    presence = final.providers["moviebox"]
    assert presence.detailPath == "/new-detail"
    for field in (
        "streamStatus", "streamVerifiedAtMs", "consecutiveEmptyFailures", "availabilityVersion",
        "lastFailureCategory", "lastPlaybackFailureAtMs", "lastPlaybackSuccessAtMs",
    ):
        assert getattr(presence, field) == getattr(expected_presence, field)


def test_catalog_upgrade_chunks_weak_deletes_with_their_canonical_writes(monkeypatch):
    from ei.v3_repository import _shard_id_for_media_key
    from storage.sqlite_firestore import SqliteTransaction

    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="chunk_catalog", db_override=db)
    weak_records = [
        CatalogRecordV3(canonicalId=f"moviebox:{i}", mediaKey=f"moviebox:{i}", title=f"Title {i}")
        for i in range(250)
    ]
    repo.upsert_catalog_records(weak_records)
    upgrades = [rec.model_copy(update={"canonicalId": f"imdb:tt{i:07d}"}) for i, rec in enumerate(weak_records)]
    targets_by_weak = {weak.canonicalId: target.canonicalId for weak, target in zip(weak_records, upgrades)}
    weak_keys_by_doc_id = {
        repo._catalog_record_doc(db, _shard_id_for_media_key(key), key).id: key
        for key in targets_by_weak
    }

    operations = []
    deleted = set()
    original_get = SqliteTransaction.get
    original_set = SqliteTransaction.set
    original_delete = SqliteTransaction.delete

    def track_get(tx, ref):
        operations.append(("get", ref.id))
        return original_get(tx, ref)

    def track_set(tx, ref, data, **kwargs):
        cid = data.get("canonicalId") if isinstance(data, dict) and "redirectTo" not in data else None
        operations.append(("set", cid or ref.id))
        return original_set(tx, ref, data, **kwargs)

    def track_delete(tx, ref):
        weak_id = weak_keys_by_doc_id[ref.id]
        operations.append(("delete", weak_id))
        deleted.add(weak_id)
        return original_delete(tx, ref)

    original_run = repo._run_db_tx

    def check_transaction(db_arg, firebase, callback):
        operations.clear()
        result = original_run(db_arg, firebase, callback)
        assert len(operations) <= 450
        for index, (operation, key) in enumerate(operations):
            if operation == "delete":
                assert ("set", targets_by_weak[key]) in operations[:index]
        return result

    monkeypatch.setattr(SqliteTransaction, "get", track_get)
    monkeypatch.setattr(SqliteTransaction, "set", track_set)
    monkeypatch.setattr(SqliteTransaction, "delete", track_delete)
    monkeypatch.setattr(repo, "_run_db_tx", check_transaction)
    repo.upsert_catalog_records(upgrades)
    assert deleted == set(targets_by_weak)


def test_catalog_upsert_indexes_fields_loaded_only_in_the_transaction():
    from ei.v3_models import ProviderPresenceV3

    db = SqliteFirestoreClient(":memory:")
    first = EiV3Repository(prefix="index_catalog", db_override=db)
    stale = EiV3Repository(prefix="index_catalog", db_override=db)
    base = CatalogRecordV3(canonicalId="moviebox:222", mediaKey="moviebox:222", title="Alias Target")
    first.upsert_catalog_records([base])
    stale._load_catalog_shards()
    first.upsert_catalog_records([base.model_copy(update={
        "imdbId": "tt2222222",
        "tmdbId": "222",
        "releaseYear": 2025,
        "metadataVersion": "enriched",
        "providers": {"provider:alias": ProviderPresenceV3(
            providerId="provider", providerItemId="222", mediaKey="provider:alternate",
        )},
    })])
    stale.upsert_catalog_records([base.model_copy(update={"hydrationStatus": "COMPLETE"})])

    for alias in ("imdb:tt2222222", "tmdb:222", "provider:222", "provider:alternate", "provider:alias"):
        assert stale.resolve_canonical_id(alias) == base.canonicalId
    assert stale._title_year_to_canonical["movie:alias target:2025"] == base.canonicalId


@pytest.mark.parametrize(("field", "preference"), [
    ("audioTrackPreferences", {"en": 2.0}),
    ("subtitleLanguagePreferences", {"es": 2.0}),
    ("negativeGenreAttribution", {"horror": {"entity": 2.0}}),
])
def test_guest_link_preserves_account_with_only_one_preference(field, preference, monkeypatch):
    from ei.repository import InMemoryEiRepository

    monkeypatch.setattr("ei.v3_repository.get_ei_repository", InMemoryEiRepository)
    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="link_preferences", db_override=db)
    account, guest = "account:pref", "guest:pref"
    repo.save_profile(account, UserUnderstandingProfileV3(scopeKey=account, **{field: preference}))
    repo.save_profile(guest, UserUnderstandingProfileV3(
        scopeKey=guest, explicitPreferences={"genre:comedy": 1.0}, summaryNarrative="Guest profile",
    ))

    assert repo.link_guest_to_account_v3(guest, account)["profileMerged"] == 1
    final = repo.get_profile(account)
    assert getattr(final, field) == preference
    assert final.explicitPreferences == {"genre:comedy": 1.0}
    assert final.summaryNarrative == ""


@pytest.mark.parametrize("failure_stage", ["migration", "cleanup"])
def test_guest_link_returns_503_and_retains_legacy_source_until_retry(monkeypatch, failure_stage):
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from ei import routes
    from ei.models import SyncEntityEnvelope
    from ei.repository import EiPersistenceError, InMemoryEiRepository

    guest, account = "guest:link-retry", "account:link-retry"
    v2_repo = InMemoryEiRepository()
    v2_repo.upsert_sync_items(guest, [
        SyncEntityEnvelope(entityType="movie_watchlist", entityId="movie", updatedAtMs=1),
    ])
    db = SqliteFirestoreClient(":memory:")
    v3_repo = EiV3Repository(prefix="link_retry", db_override=db)
    monkeypatch.setenv("LATERBOX_STORAGE_BACKEND", "sqlite")
    monkeypatch.setattr(routes, "get_ei_repository", lambda: v2_repo)
    monkeypatch.setattr("ei.v3_repository.get_ei_repository", lambda: v2_repo)
    monkeypatch.setattr("ei.v3_repository.get_ei_v3_repository", lambda: v3_repo)
    monkeypatch.setattr(routes.security, "resolve_ei_identity", lambda *a, **kw: SimpleNamespace(scope_key=account))
    monkeypatch.setattr(routes.security, "verify_firebase_guest_id_token", lambda token: {"uid": "link-retry"})

    async def synthesize(*args, **kwargs):
        return SimpleNamespace(profileVersion=1), None

    monkeypatch.setattr(routes.user_understanding, "synthesize_user_understanding", synthesize)

    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.security.require_api_auth] = lambda: None
    client = TestClient(app)

    def link():
        return client.post("/ei/v2/sync/link-guest", headers={"X-Laterbox-Guest-Token": "token"}, json={})

    def fail(*args):
        raise EiPersistenceError("Simulated storage outage")

    with monkeypatch.context() as failing:
        if failure_stage == "migration":
            failing.setattr(v3_repo, "_stream_all_subcollection_snaps", fail)
        else:
            failing.setattr(v2_repo, "delete_scope_data", fail)
        response = link()
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "ei_persistence_unavailable"
        assert len(v2_repo.pull_sync_items(guest)[0]) == 1

    assert link().status_code == 200
    assert not v2_repo.pull_sync_items(guest)[0]
    assert len(v2_repo.pull_sync_items(account)[0]) == 1


@pytest.mark.parametrize("payload", [
    {"error": "Login failed"},
    {"data": ["invalid envelope"]},
    {"data": {"token": "  "}},
    {"data": {"token": {"invalid": "shape"}}},
])
def test_failed_visitor_login_cannot_replace_token_from_x_user(monkeypatch, payload):
    from types import SimpleNamespace

    import api

    engine = api.MovieBoxEngine()
    engine._native_v4_token = "existing-token"
    monkeypatch.setattr(api, "NATIVE_HOST_POOL", ["https://upstream.example"])
    monkeypatch.setattr(engine, "_http_post", lambda *a, **kw: SimpleNamespace(
        status_code=200,
        headers={"x-user": '{"token": "stale-token"}'},
        json=lambda: payload,
    ))

    with pytest.raises(HTTPException) as exc:
        engine._v4_visitor_login(force=True)
    assert exc.value.status_code == 502
    assert engine._native_v4_token == "existing-token"


# ---------------------------------------------------------------------------
# Pass 3 review regression tests (PR #16)
# ---------------------------------------------------------------------------


def test_pass3_guest_link_retains_events_and_feedback_arriving_during_migration(monkeypatch):
    from ei.repository import EiPersistenceError, InMemoryEiRepository
    from ei.v3_models import EiV3Event, FeedbackEventV3

    monkeypatch.setattr("ei.v3_repository.get_ei_repository", InMemoryEiRepository)
    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="pass3_link_race", db_override=db)
    guest, account = "guest:race", "account:race"
    repo.save_profile(guest, UserUnderstandingProfileV3(scopeKey=guest, summaryNarrative="Guest"))
    repo.ingest_events(guest, [
        EiV3Event(eventId="ev_before", scopeKey=guest, signalType="DETAIL_VIEW", targetKey="moviebox:1", createdAtMs=10),
    ])
    repo.ingest_feedback(guest, [
        FeedbackEventV3(feedbackId="fb_before", recommendationId="rec_before", scopeKey=guest, mediaKey="moviebox:1", action="explicit_like", createdAtMs=10),
    ])

    original_ingest_fb = repo.ingest_feedback
    injected = {"done": False}

    def inject_mid_migration(scope_key, events, *args, **kwargs):
        res = original_ingest_fb(scope_key, events, *args, **kwargs)
        if scope_key == account and not injected["done"]:
            injected["done"] = True
            repo.ingest_events(guest, [
                EiV3Event(eventId="ev_mid", scopeKey=guest, signalType="DETAIL_VIEW", targetKey="moviebox:2", createdAtMs=20),
            ])
            original_ingest_fb(guest, [
                FeedbackEventV3(feedbackId="fb_mid", recommendationId="rec_mid", scopeKey=guest, mediaKey="moviebox:2", action="dismiss", createdAtMs=20),
            ])
        return res

    monkeypatch.setattr(repo, "ingest_feedback", inject_mid_migration)

    with pytest.raises(EiPersistenceError, match="New guest data arrived"):
        repo.link_guest_to_account_v3(guest, account)

    # First-wave items moved; mid-migration arrivals retained on guest for retry.
    assert injected["done"] is True
    guest_ev_ids = {e.eventId for e in repo.list_recent_events(guest, limit=10)}
    assert guest_ev_ids == {"ev_mid"}
    guest_fb_ids = {f.id for f in repo._feedback_col(db, guest).stream()}
    assert guest_fb_ids == {"fb_mid"}
    assert repo._user_doc(db, guest).get().exists is True

    # Retry migrates remaining arrivals and then deletes the guest doc cleanly.
    repo.link_guest_to_account_v3(guest, account)
    assert repo._user_doc(db, guest).get().exists is False
    acc_ev_ids = {e.eventId for e in repo.list_recent_events(account, limit=10)}
    assert {"ev_before", "ev_mid"}.issubset(acc_ev_ids)
    acc_fb_ids = {f.id for f in repo._feedback_col(db, account).stream()}
    assert {"fb_before", "fb_mid"}.issubset(acc_fb_ids)


def test_pass3_guest_link_retains_modified_event_payload_during_migration(monkeypatch):
    from ei.repository import EiPersistenceError, InMemoryEiRepository
    from ei.v3_models import EiV3Event

    monkeypatch.setattr("ei.v3_repository.get_ei_repository", InMemoryEiRepository)
    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="pass3_link_mod", db_override=db)
    guest, account = "guest:mod", "account:mod"
    ev = EiV3Event(eventId="ev_same", scopeKey=guest, signalType="DETAIL_VIEW", targetKey="moviebox:1", createdAtMs=10)
    repo.ingest_events(guest, [ev])

    original_ingest_ev = repo.ingest_events
    mutated = {"done": False}

    def mutate_same_event(scope_key, events, *args, **kwargs):
        res = original_ingest_ev(scope_key, events, *args, **kwargs)
        if scope_key == account and not mutated["done"]:
            mutated["done"] = True
            updated = ev.model_copy(update={"targetKey": "moviebox:999", "createdAtMs": 30})
            repo._events_col(db, guest).document("ev_same").set(updated.model_dump(mode="json"))
        return res

    monkeypatch.setattr(repo, "ingest_events", mutate_same_event)
    with pytest.raises(EiPersistenceError, match="New guest data arrived"):
        repo.link_guest_to_account_v3(guest, account)

    kept = repo._events_col(db, guest).document("ev_same").get()
    assert kept.exists is True
    assert kept.to_dict()["targetKey"] == "moviebox:999"


def test_pass3_stale_worker_follows_catalog_redirects_and_survives_cycles():
    from ei.v3_models import ProviderPresenceV3
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    writer = EiV3Repository(prefix="pass3_redir", db_override=db)
    stale = EiV3Repository(prefix="pass3_redir", db_override=db)

    weak = CatalogRecordV3(
        canonicalId="moviebox:500",
        mediaKey="moviebox:500",
        providerId="moviebox",
        titleId="500",
        title="Redirect Target",
        providers={"moviebox": ProviderPresenceV3(providerId="moviebox", providerItemId="500", mediaKey="moviebox:500", lastVerifiedAtMs=10)},
    )
    writer.upsert_catalog_records([weak])
    stale._load_catalog_shards()

    stale_worker2 = EiV3Repository(prefix="pass3_redir", db_override=db)
    writer.upsert_catalog_records([weak])
    stale_worker2._load_catalog_shards()

    # Upgrade weak -> imdb:tt0000500 on writer; both stale workers still cache moviebox:500.
    upgraded = weak.model_copy(update={"canonicalId": "imdb:tt0000500", "imdbId": "tt0000500"})
    writer.upsert_catalog_records([upgraded])
    assert not writer._catalog_record_doc(db, _shard_id_for_media_key("moviebox:500"), "moviebox:500").get().exists
    assert writer._catalog_redirect_doc(db, "moviebox:500").get().to_dict()["redirectTo"] == "imdb:tt0000500"

    # Stale worker records playback outcome on old alias -> follows redirect, does NOT recreate weak doc.
    out = stale.record_provider_stream_outcome("moviebox", "500", playable=True)
    assert out is not None
    assert out.canonicalId == "imdb:tt0000500"
    assert not writer._catalog_record_doc(db, _shard_id_for_media_key("moviebox:500"), "moviebox:500").get().exists
    assert writer._catalog_record_doc(db, _shard_id_for_media_key("imdb:tt0000500"), "imdb:tt0000500").get().to_dict()["providers"]["moviebox"]["streamStatus"] == "PLAYABLE"

    # Second stale worker upserts old alias -> follows redirect, merges into canonical, does NOT recreate weak doc.
    stale_worker2.upsert_catalog_records([weak.model_copy(update={"synopsis": "Merged via redirect path"})])
    assert not writer._catalog_record_doc(db, _shard_id_for_media_key("moviebox:500"), "moviebox:500").get().exists
    canon_doc = writer._catalog_record_doc(db, _shard_id_for_media_key("imdb:tt0000500"), "imdb:tt0000500").get().to_dict()
    assert canon_doc["synopsis"] == "Merged via redirect path"

    # Redirect cycles terminate cleanly without hanging.
    writer._catalog_redirect_doc(db, "cycle:a").set({"fromCanonicalId": "cycle:a", "redirectTo": "cycle:b", "canonicalId": "cycle:b"})
    writer._catalog_redirect_doc(db, "cycle:b").set({"fromCanonicalId": "cycle:b", "redirectTo": "cycle:a", "canonicalId": "cycle:a"})
    with db.transaction() as tx:
        resolved, hops, resolved_ok = writer._follow_catalog_redirect_in_tx(db, tx, "cycle:a")
    assert resolved in {"cycle:a", "cycle:b"}
    assert hops <= 4
    assert resolved_ok is False


def test_pass3_concurrent_catalog_publish_rebuilds_from_db_and_rejects_stale_gen(monkeypatch):
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    worker_a = EiV3Repository(prefix="pass3_pub", db_override=db)
    worker_b = EiV3Repository(prefix="pass3_pub", db_override=db)

    rec_a = CatalogRecordV3(canonicalId="imdb:tt0001001", mediaKey="moviebox:1001", title="Title A", available=True)
    rec_b = CatalogRecordV3(canonicalId="imdb:tt0001002", mediaKey="moviebox:1002", title="Title B", available=True)
    worker_a._load_catalog_shards()
    worker_b._load_catalog_shards()

    original_bump = worker_a._bump_catalog_publish_generation
    interleaved = {"done": False}

    def bump_after_worker_b(db_arg, fb_fs, dirty_shards):
        res = original_bump(db_arg, fb_fs, dirty_shards)
        if not interleaved["done"]:
            interleaved["done"] = True
            # Worker B commits and publishes gen=2 BEFORE worker A finishes publishing gen=1.
            worker_b.upsert_catalog_records([rec_b])
        return res

    monkeypatch.setattr(worker_a, "_bump_catalog_publish_generation", bump_after_worker_b)
    worker_a.upsert_catalog_records([rec_a])

    assert interleaved["done"] is True
    pool = worker_b._catalog_col(db).document("serving_pool").get().to_dict()
    pool_ids = {r["canonicalId"] for r in pool["records"]}
    assert pool_ids == {"imdb:tt0001001", "imdb:tt0001002"}
    assert pool["publishGeneration"] == 2

    # Manifests for both shards also retain their respective titles.
    for cid in ("imdb:tt0001001", "imdb:tt0001002"):
        sid = _shard_id_for_media_key(cid)
        manifest = worker_b._catalog_col(db).document(sid).get().to_dict()
        assert cid in manifest["canonicalIds"]

    # Stale worker A invalidated its cache after losing generation race.
    assert worker_a._serving_pool_cache_exp == 0.0
    assert worker_a._catalog_cache_exp == 0.0


def test_pass3_catalog_tx_preserves_newer_metadata_version_and_embedding():
    db = SqliteFirestoreClient(":memory:")
    fresh = EiV3Repository(prefix="pass3_meta", db_override=db)
    stale = EiV3Repository(prefix="pass3_meta", db_override=db)

    v1 = CatalogRecordV3(
        canonicalId="imdb:tt0002001",
        mediaKey="moviebox:2001",
        title="Old Title",
        synopsis="Old",
        releaseYear=2020,
        country="FR",
        runtimeMinutes=90,
        metadataVersion="v1",
        updatedAtMs=100,
    )
    fresh.upsert_catalog_records([v1])
    stale._load_catalog_shards()

    v2_vec = [0.2] * 256
    v2 = v1.model_copy(update={
        "title": "New Canonical Title",
        "synopsis": "Much richer newer synopsis",
        "releaseYear": 2024,
        "country": "US",
        "runtimeMinutes": 135,
        "metadataVersion": "v2",
        "embedding256": v2_vec,
        "embeddingSourceMetadataVersion": "v2",
        "embeddingVersion": 1,
        "embeddingGeneratedAtMs": 200,
        "updatedAtMs": 200,
    })
    fresh.upsert_catalog_records([v2])

    # Stale worker sends v1 record with a stale embedding (even higher embeddingVersion!) and hydrationStatus update.
    v1_vec = [0.9] * 256
    stale.upsert_catalog_records([v1.model_copy(update={
        "hydrationStatus": "COMPLETE",
        "embedding256": v1_vec,
        "embeddingSourceMetadataVersion": "v1",
        "embeddingVersion": 5,
        "embeddingGeneratedAtMs": 300,
    })])

    reader = EiV3Repository(prefix="pass3_meta", db_override=db)
    final = reader.resolve_catalog_record("imdb:tt0002001")
    assert final is not None
    assert final.metadataVersion == "v2"
    assert final.releaseYear == 2024
    assert final.country == "US"
    assert final.runtimeMinutes == 135
    assert final.synopsis == "Much richer newer synopsis"
    assert final.hydrationStatus == "COMPLETE"
    assert final.embedding256 == v2_vec
    assert final.embeddingSourceMetadataVersion == "v2"


def test_pass3_older_alias_merge_cannot_undo_resource_recovery():
    from ei.v3_models import ProviderPresenceV3

    old_unavail = ProviderPresenceV3(
        providerId="moviebox",
        providerItemId="777",
        mediaKey="moviebox:777",
        hasResourceFlag=False,
        streamStatus="UNAVAILABLE",
        streamVerifiedAtMs=100,
        lastVerifiedAtMs=100,
        lastPlaybackFailureAtMs=100,
        consecutiveEmptyFailures=2,
        lastFailureCategory="no_resource",
    )
    recovered = ProviderPresenceV3(
        providerId="moviebox",
        providerItemId="777",
        mediaKey="moviebox:777",
        hasResourceFlag=True,
        streamStatus="UNKNOWN",
        streamVerifiedAtMs=200,
        lastVerifiedAtMs=200,
        resourceRecoveredAtMs=200,
    )

    # Merging in either order preserves recovery and rejects stale pre-recovery UNAVAILABLE.
    m1 = EiV3Repository._merge_provider_presence(recovered, old_unavail)
    assert m1.hasResourceFlag is True
    assert m1.streamStatus == "UNKNOWN"
    assert m1.resourceRecoveredAtMs == 200
    assert m1.lastFailureCategory == ""

    m2 = EiV3Repository._merge_provider_presence(old_unavail, recovered)
    assert m2.hasResourceFlag is True
    assert m2.streamStatus == "UNKNOWN"
    assert m2.resourceRecoveredAtMs == 200
    assert m2.lastFailureCategory == ""

    # Even a stale alias with a newer lastVerifiedAtMs but old streamVerifiedAtMs <= recovery_ts is rejected.
    stale_touched = old_unavail.model_copy(update={"lastVerifiedAtMs": 300})
    m3 = EiV3Repository._merge_provider_presence(recovered, stale_touched)
    assert m3.hasResourceFlag is True
    assert m3.streamStatus == "UNKNOWN"
    assert m3.resourceRecoveredAtMs == 200

    # A genuinely newer failure AFTER recovery IS accepted.
    new_unavail = old_unavail.model_copy(update={"streamVerifiedAtMs": 350, "lastVerifiedAtMs": 350, "lastPlaybackFailureAtMs": 350})
    m4 = EiV3Repository._merge_provider_presence(recovered, new_unavail)
    assert m4.hasResourceFlag is False
    assert m4.streamStatus == "UNAVAILABLE"


def test_pass3_guest_link_migrates_negative_attribution_and_supports_undo(monkeypatch):
    from ei.repository import InMemoryEiRepository
    from ei.v3_models import FeedbackEventV3
    from ei.v3_understanding import apply_feedback_events_to_profile_v3

    monkeypatch.setattr("ei.v3_repository.get_ei_repository", InMemoryEiRepository)
    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="pass3_neg_attr", db_override=db)
    guest, account = "guest:neg", "account:neg"

    # Account already has drama weight and its own attribution entry for movie:conflict.
    repo.save_profile(account, UserUnderstandingProfileV3(
        scopeKey=account,
        summaryNarrative="Account profile",
        negativePreferences={"drama": 1.2, "title:movie:conflict": 1.6},
        negativeGenreAttribution={"movie:conflict": {"drama": 0.4}},
    ))
    repo.save_profile(guest, UserUnderstandingProfileV3(
        scopeKey=guest,
        summaryNarrative="Guest profile",
        negativePreferences={"horror": 0.4, "drama": 0.4, "title:movie:guest": 1.6, "title:movie:conflict": 1.6},
        negativeGenreAttribution={
            "movie:guest": {"horror": 0.4, "drama": 0.4},
            "movie:conflict": {"thriller": 0.4},
        },
    ))

    repo.link_guest_to_account_v3(guest, account)
    linked = repo.get_profile(account)
    assert linked is not None
    # Account conflict entry preserved; guest attribution filtered to only imported weight ("horror").
    assert linked.negativeGenreAttribution["movie:conflict"] == {"drama": 0.4}
    assert linked.negativeGenreAttribution["movie:guest"] == {"horror": 0.4}

    # Undoing guest dislike reverses ONLY "horror", leaving account's "drama" intact.
    after_undo, _, _ = apply_feedback_events_to_profile_v3(
        linked,
        [FeedbackEventV3(feedbackId="fb_undo", recommendationId="rec_undo", scopeKey=account, mediaKey="movie:guest", action="reaction_cleared", createdAtMs=50)],
    )
    assert "horror" not in after_undo.negativePreferences
    assert after_undo.negativePreferences["drama"] == 1.2
    assert "movie:guest" not in after_undo.negativeGenreAttribution
    assert after_undo.negativeGenreAttribution["movie:conflict"] == {"drama": 0.4}


def test_pass3_sqlite_merge_empty_map_replaces_existing_values():
    from google.cloud import firestore as fb_fs

    db = SqliteFirestoreClient(":memory:")
    ref = db.collection("test_empty_map").document("doc1")
    ref.set({
        "topMap": {"a": 1, "b": 2},
        "nested": {"negativeGenreAttribution": {"mk1": {"horror": 0.4}}, "keep": "yes"},
        "removeMe": "gone",
        "keepMap": {"x": 1},
    })

    ref.set({
        "topMap": {},
        "nested": {"negativeGenreAttribution": {}},
        "keepMap": {"y": 2},
        "removeMe": fb_fs.DELETE_FIELD,
    }, merge=True)

    data = ref.get().to_dict()
    assert data["topMap"] == {}
    assert data["nested"] == {"negativeGenreAttribution": {}, "keep": "yes"}
    assert data["keepMap"] == {"x": 1, "y": 2}
    assert "removeMe" not in data


# ---------------------------------------------------------------------------
# Pass 4 Review Fixes (PR #16) Regression Tests
# ---------------------------------------------------------------------------


def test_pass4_partial_inline_shard_upsert_preserves_siblings_and_does_not_resurrect_deleted_alias():
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="pass4_inline_shard", db_override=db)

    rec_a = CatalogRecordV3(canonicalId="imdb:tt4000001", mediaKey="moviebox:4001", title="Inline A", synopsis="Old A", available=True)
    rec_b = CatalogRecordV3(canonicalId="imdb:tt4000002", mediaKey="moviebox:4002", title="Inline B", synopsis="Keep B", available=True)
    rec_c_weak = CatalogRecordV3(canonicalId="moviebox:4003", mediaKey="moviebox:4003", title="Inline C", synopsis="Legacy C synopsis", available=True)

    # Put A and B in the same shard manifest inline (find a pair that shares a shard).
    sid_a = _shard_id_for_media_key(rec_a.canonicalId)
    for n in range(4002, 4200):
        cand_id = f"imdb:tt{n:07d}"
        if _shard_id_for_media_key(cand_id) == sid_a:
            rec_b = rec_b.model_copy(update={"canonicalId": cand_id, "mediaKey": f"moviebox:{n}"})
            break
    for n in range(4200, 4400):
        cand_weak = f"moviebox:{n}"
        if _shard_id_for_media_key(cand_weak) == sid_a:
            rec_c_weak = rec_c_weak.model_copy(update={"canonicalId": cand_weak, "mediaKey": cand_weak})
            break
    assert _shard_id_for_media_key(rec_b.canonicalId) == sid_a
    assert _shard_id_for_media_key(rec_c_weak.canonicalId) == sid_a

    # Seed legacy inline shard manifest with NO per-record subcollection docs.
    repo._catalog_col(db).document(sid_a).set({
        "shardId": sid_a,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 3,
        "canonicalIds": [rec_a.canonicalId, rec_b.canonicalId, rec_c_weak.canonicalId],
        "records": {
            rec_a.canonicalId: rec_a.model_dump(mode="json"),
            rec_b.canonicalId: rec_b.model_dump(mode="json"),
            rec_c_weak.canonicalId: rec_c_weak.model_dump(mode="json"),
        },
    })

    # Upsert A and upgrade weak inline alias C -> imdb:tt4000003.
    repo.upsert_catalog_records([
        rec_a.model_copy(update={"synopsis": "Updated A"}),
        rec_c_weak.model_copy(update={"canonicalId": "imdb:tt4000003", "imdbId": "tt4000003", "synopsis": ""}),
    ])

    # A is migrated to per-record doc with updated synopsis; B survives in manifest inline records & serving pool; C is not resurrected.
    manifest = repo._catalog_col(db).document(sid_a).get().to_dict()
    assert rec_a.canonicalId not in manifest["records"]
    assert rec_c_weak.canonicalId not in manifest["records"]
    assert rec_b.canonicalId in manifest["records"]
    assert manifest["migratedToPerRecordDocs"] is False
    assert rec_b.canonicalId in manifest["canonicalIds"]
    assert rec_c_weak.canonicalId not in manifest["canonicalIds"]

    pool = repo._catalog_col(db).document("serving_pool").get().to_dict()
    pool_ids = {r["canonicalId"] for r in pool["records"]}
    assert {rec_a.canonicalId, rec_b.canonicalId, "imdb:tt4000003"}.issubset(pool_ids)
    assert rec_c_weak.canonicalId not in pool_ids

    # Redirect exists for C and upgraded canonical record preserved legacy C's synopsis.
    assert repo._catalog_redirect_doc(db, rec_c_weak.canonicalId).get().to_dict()["redirectTo"] == "imdb:tt4000003"
    sid_c_new = _shard_id_for_media_key("imdb:tt4000003")
    upgraded_c = repo._catalog_record_doc(db, sid_c_new, "imdb:tt4000003").get().to_dict()
    assert upgraded_c["synopsis"] == "Legacy C synopsis"

    # Fresh reader sees A (updated), B (inline), and upgraded C — not deleted weak alias C.
    reader = EiV3Repository(prefix="pass4_inline_shard", db_override=db)
    loaded = reader._load_catalog_shards()
    assert loaded[sid_a].records[rec_a.canonicalId].synopsis == "Updated A"
    assert loaded[sid_a].records[rec_b.canonicalId].synopsis == "Keep B"
    assert rec_c_weak.canonicalId not in loaded[sid_a].records

    # Now upsert B -> migrates B to per-record doc, clears inline map, and marks shard migrated.
    repo.upsert_catalog_records([rec_b.model_copy(update={"synopsis": "Updated B"})])
    manifest_after = repo._catalog_col(db).document(sid_a).get().to_dict()
    assert manifest_after["records"] == {}
    assert manifest_after["migratedToPerRecordDocs"] is True


def test_pass4_playback_outcome_on_unmigrated_inline_record_migrates_safely():
    from ei.v3_models import ProviderPresenceV3
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="pass4_inline_outcome", db_override=db)
    now_ms = int(time.time() * 1000)

    rec_a = CatalogRecordV3(
        canonicalId="imdb:tt5000001",
        mediaKey="moviebox:5001",
        providerId="moviebox",
        titleId="5001",
        title="Inline Outcome A",
        available=True,
        providers={"moviebox": ProviderPresenceV3(providerId="moviebox", providerItemId="5001", mediaKey="moviebox:5001", streamStatus="UNKNOWN")},
    )
    sid = _shard_id_for_media_key(rec_a.canonicalId)
    rec_b_id = "imdb:tt5000002"
    rec_b_num = "5002"
    for n in range(5002, 5200):
        cand = f"imdb:tt{n:07d}"
        if _shard_id_for_media_key(cand) == sid:
            rec_b_id = cand
            rec_b_num = str(n)
            break
    rec_b = CatalogRecordV3(
        canonicalId=rec_b_id,
        mediaKey=f"moviebox:{rec_b_num}",
        providerId="moviebox",
        titleId=rec_b_num,
        title="Inline Outcome B",
        available=True,
        providers={"moviebox": ProviderPresenceV3(
            providerId="moviebox",
            providerItemId=rec_b_num,
            mediaKey=f"moviebox:{rec_b_num}",
            streamStatus="PLAYABLE",
            streamVerifiedAtMs=now_ms,
            lastVerifiedAtMs=now_ms,
        )},
    )

    repo._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 2,
        "canonicalIds": [rec_a.canonicalId, rec_b.canonicalId],
        "records": {
            rec_a.canonicalId: rec_a.model_dump(mode="json"),
            rec_b.canonicalId: rec_b.model_dump(mode="json"),
        },
    })

    # Pre-warm shard cache and serving pool so we verify A and B are not evicted.
    repo._load_catalog_shards()
    repo._serving_pool_records = [rec_a, rec_b]

    # Record playback outcome on unmigrated inline record A.
    out_a = repo.record_provider_stream_outcome("moviebox", "5001", playable=True)
    assert out_a is not None
    assert out_a.canonicalId == rec_a.canonicalId
    assert out_a.providers["moviebox"].streamStatus == "PLAYABLE"

    # A is migrated to its per-record doc and removed from inline map; sibling B remains intact inline.
    a_doc = repo._catalog_record_doc(db, sid, rec_a.canonicalId).get()
    assert a_doc.exists is True
    assert a_doc.to_dict()["providers"]["moviebox"]["streamStatus"] == "PLAYABLE"
    manifest = repo._catalog_col(db).document(sid).get().to_dict()
    assert rec_a.canonicalId not in manifest["records"]
    assert rec_b.canonicalId in manifest["records"]
    assert manifest["migratedToPerRecordDocs"] is False
    assert {r.canonicalId for r in repo._serving_pool_records} == {rec_a.canonicalId, rec_b.canonicalId}

    # Unchanged outcome on unmigrated inline record B (within 6h) must NOT return None or evict B.
    out_b = repo.record_provider_stream_outcome("moviebox", rec_b_num, playable=True)
    assert out_b is not None
    assert out_b.canonicalId == rec_b.canonicalId
    assert rec_b.canonicalId in repo._catalog_shards[sid].records
    assert {r.canonicalId for r in repo._serving_pool_records} == {rec_a.canonicalId, rec_b.canonicalId}


def test_pass4_alias_chunking_merges_deletes_and_redirects_91_plus_aliases():
    from ei.v3_models import ProviderPresenceV3
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="pass4_alias_chunk", db_override=db)

    # Seed 95 weak aliases that will all merge into the same imdb canonical target (splits into 90 + 5).
    # Give each alias a distinct releaseYear/title initially, then merge them via matching imdbId in one upsert batch.
    alias_count = 95
    target_imdb = "tt9191919"
    target_cid = f"imdb:{target_imdb}"
    alias_cids: List[str] = []
    seed_recs: List[CatalogRecordV3] = []
    for i in range(alias_count):
        aid = f"moviebox:alias_{i:03d}"
        alias_cids.append(aid)
        seed_recs.append(
            CatalogRecordV3(
                canonicalId=aid,
                mediaKey=aid,
                providerId="moviebox",
                titleId=f"alias_{i:03d}",
                title=f"Alias Movie {i:03d}",
                releaseYear=1920 + i,
                keywords=[f"kw_{i:03d}"],
                providers={
                    "moviebox": ProviderPresenceV3(
                        providerId="moviebox",
                        providerItemId=f"alias_{i:03d}",
                        mediaKey=aid,
                    )
                },
            )
        )
    repo.upsert_catalog_records(seed_recs)

    # Verify all 95 alias docs exist before upgrade.
    for aid in alias_cids:
        assert repo._catalog_record_doc(db, _shard_id_for_media_key(aid), aid).get().exists is True

    # Upgrade all 95 aliases to the single canonical ID in one batch (90 + 5 split groups for the same target).
    upgrade_recs = [
        CatalogRecordV3(
            canonicalId=target_cid,
            imdbId=target_imdb,
            mediaKey=aid,
            providerId="moviebox",
            titleId=f"alias_{i:03d}",
            title="Unified Canonical Title",
            keywords=[f"kw_{i:03d}"],
        )
        for i, aid in enumerate(alias_cids)
    ]
    repo.upsert_catalog_records(upgrade_recs)

    # Canonical doc exists and EVERY ONE of the 95 alias docs is deleted & redirected (none of the first 90 dropped!).
    target_doc = repo._catalog_record_doc(db, _shard_id_for_media_key(target_cid), target_cid).get()
    assert target_doc.exists is True
    for aid in alias_cids:
        assert repo._catalog_record_doc(db, _shard_id_for_media_key(aid), aid).get().exists is False, f"alias not deleted: {aid}"
        redir = repo._catalog_redirect_doc(db, aid).get()
        assert redir.exists is True, f"alias missing redirect: {aid}"
        assert redir.to_dict()["redirectTo"] == target_cid


def test_pass4_lost_publication_race_invalidates_scoring_index(monkeypatch):
    db = SqliteFirestoreClient(":memory:")
    worker_a = EiV3Repository(prefix="pass4_score_race", db_override=db)
    worker_b = EiV3Repository(prefix="pass4_score_race", db_override=db)

    rec_0 = CatalogRecordV3(canonicalId="imdb:tt6000000", mediaKey="moviebox:6000", title="Seed Title", available=True)
    rec_a = CatalogRecordV3(canonicalId="imdb:tt6000001", mediaKey="moviebox:6001", title="Race Title A", available=True)
    rec_b = CatalogRecordV3(canonicalId="imdb:tt6000002", mediaKey="moviebox:6002", title="Race Title B", available=True)
    worker_a.upsert_catalog_records([rec_0])
    # Warm worker_a's scoring index and worker_b's cache.
    initial_idx = worker_a.get_catalog_scoring_index()
    assert initial_idx is not None
    assert {e.canonicalId for e in initial_idx} == {rec_0.canonicalId}
    worker_b._load_catalog_shards()

    orig_bump = worker_a._bump_catalog_publish_generation
    interleaved = {"done": False}

    def bump_then_worker_b(db_arg, fb_fs, dirty_shards):
        res = orig_bump(db_arg, fb_fs, dirty_shards)
        if not interleaved["done"]:
            interleaved["done"] = True
            worker_b.upsert_catalog_records([rec_b])
        return res

    monkeypatch.setattr(worker_a, "_bump_catalog_publish_generation", bump_then_worker_b)
    worker_a.upsert_catalog_records([rec_a])

    assert interleaved["done"] is True
    # Lost publication race must invalidate scoring index alongside catalog and serving-pool caches.
    assert worker_a._catalog_cache_exp == 0.0
    assert worker_a._serving_pool_cache_exp == 0.0
    assert worker_a._scoring_index is None
    assert worker_a._scoring_index_pos == {}
    assert worker_a._scoring_index_exp == 0.0

    rebuilt = worker_a.get_catalog_scoring_index()
    assert rebuilt is not None
    assert {e.canonicalId for e in rebuilt} == {rec_0.canonicalId, rec_a.canonicalId, rec_b.canonicalId}


def test_pass4_conflicting_media_attribution_merges_imported_topics_and_supports_undo(monkeypatch):
    from ei.repository import InMemoryEiRepository
    from ei.v3_models import FeedbackEventV3
    from ei.v3_understanding import apply_feedback_events_to_profile_v3

    monkeypatch.setattr("ei.v3_repository.get_ei_repository", InMemoryEiRepository)
    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="pass4_neg_merge", db_override=db)
    guest, account = "guest:neg_p4", "account:neg_p4"

    repo.save_profile(account, UserUnderstandingProfileV3(
        scopeKey=account,
        summaryNarrative="Account profile",
        negativePreferences={"drama": 1.2, "title:movie:conflict": 1.6},
        negativeGenreAttribution={"movie:conflict": {"drama": 0.4}},
    ))
    repo.save_profile(guest, UserUnderstandingProfileV3(
        scopeKey=guest,
        summaryNarrative="Guest profile",
        negativePreferences={"drama": 0.8, "horror": 0.4, "title:movie:conflict": 1.6},
        negativeGenreAttribution={
            "movie:conflict": {"drama": 0.9, "horror": 0.4, "thriller": 0.3},
        },
    ))

    repo.link_guest_to_account_v3(guest, account)
    linked = repo.get_profile(account)
    assert linked is not None
    # Existing account topic preserved; non-conflicting imported topic ("horror") merged; unimported ("thriller") excluded.
    assert linked.negativeGenreAttribution["movie:conflict"] == {"drama": 0.4, "horror": 0.4}
    assert linked.negativePreferences["drama"] == 1.2
    assert linked.negativePreferences["horror"] == 0.4

    # Undoing dislike on movie:conflict reverses BOTH account's drama delta and guest's imported horror delta.
    after_undo, _, _ = apply_feedback_events_to_profile_v3(
        linked,
        [FeedbackEventV3(feedbackId="fb_undo_p4", recommendationId="rec_undo_p4", scopeKey=account, mediaKey="movie:conflict", action="reaction_cleared", createdAtMs=50)],
    )
    assert "horror" not in after_undo.negativePreferences
    assert after_undo.negativePreferences["drama"] == pytest.approx(0.8)
    assert "movie:conflict" not in after_undo.negativeGenreAttribution


def test_pass5_concurrent_publisher_excludes_durable_redirected_inline_alias(monkeypatch):
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    writer_a = EiV3Repository(prefix="pass5_redir_race", db_override=db)
    writer_b = EiV3Repository(prefix="pass5_redir_race", db_override=db)

    alias_a = CatalogRecordV3(
        canonicalId="moviebox:p5_alias_a",
        mediaKey="moviebox:p5_alias_a",
        providerId="moviebox",
        titleId="p5_alias_a",
        title="Stale Inline Alias A",
        available=True,
    )
    sid = _shard_id_for_media_key(alias_a.canonicalId)

    # Pick sibling, canonical inline (with self-targeting mediaKey redirect), late-redirected alias, and writer B's upsert on the same shard.
    same_shard_ids: List[str] = []
    for n in range(7000010, 7000500):
        cand = f"imdb:tt{n}"
        if _shard_id_for_media_key(cand) == sid:
            same_shard_ids.append(cand)
            if len(same_shard_ids) >= 4:
                break
    assert len(same_shard_ids) == 4
    sib_id, keep_inline_id, late_alias_id, writer_b_id = same_shard_ids

    sib_b = CatalogRecordV3(canonicalId=sib_id, mediaKey="moviebox:p5_sib_b", title="Keep Inline B", available=True)
    keep_inline = CatalogRecordV3(
        canonicalId=keep_inline_id,
        mediaKey="moviebox:p5_self_mk",
        title="Canonical Inline With Redirected MediaKey",
        available=True,
    )
    late_alias = CatalogRecordV3(
        canonicalId=late_alias_id,
        mediaKey="moviebox:p5_late_alias",
        title="Late Redirected Inline Alias",
        available=True,
    )
    canonical_a = CatalogRecordV3(
        canonicalId="imdb:tt7000001",
        mediaKey="moviebox:p5_alias_a",
        title="Upgraded Canonical A",
        available=True,
    )
    writer_b_rec = CatalogRecordV3(
        canonicalId=writer_b_id,
        mediaKey="moviebox:p5_writer_b",
        title="Writer B Unrelated Record",
        available=True,
    )

    # Seed shard manifest with inline records before writer A cleans the manifest.
    writer_a._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 4,
        "canonicalIds": [alias_a.canonicalId, sib_b.canonicalId, keep_inline.canonicalId, late_alias.canonicalId],
        "records": {
            alias_a.canonicalId: alias_a.model_dump(mode="json"),
            sib_b.canonicalId: sib_b.model_dump(mode="json"),
            keep_inline.canonicalId: keep_inline.model_dump(mode="json"),
            late_alias.canonicalId: late_alias.model_dump(mode="json"),
        },
    })

    # Simulate writer A having committed canonical A + redirect for alias_a, plus a redirect from
    # keep_inline's mediaKey pointing TO keep_inline itself (must NOT drop keep_inline).
    sid_a_new = _shard_id_for_media_key(canonical_a.canonicalId)
    writer_a._catalog_record_doc(db, sid_a_new, canonical_a.canonicalId).set(canonical_a.model_dump(mode="json"))
    writer_a._catalog_redirect_doc(db, alias_a.canonicalId).set({
        "fromCanonicalId": alias_a.canonicalId,
        "redirectTo": canonical_a.canonicalId,
        "canonicalId": canonical_a.canonicalId,
    })
    writer_a._catalog_redirect_doc(db, keep_inline.mediaKey).set({
        "fromCanonicalId": keep_inline.mediaKey,
        "redirectTo": keep_inline.canonicalId,
        "canonicalId": keep_inline.canonicalId,
    })

    # Inject a concurrent redirect for late_alias AFTER _load_durable_catalog_shards_from_db finishes
    # and BEFORE _tx_pub_manifest executes, verifying _tx_pub_manifest strips it atomically.
    orig_load_durable = writer_b._load_durable_catalog_shards_from_db
    injected = {"done": False}

    def load_then_commit_late_redirect(*args, **kwargs):
        res = orig_load_durable(*args, **kwargs)
        if not injected["done"]:
            injected["done"] = True
            writer_a._catalog_redirect_doc(db, late_alias.canonicalId).set({
                "fromCanonicalId": late_alias.canonicalId,
                "redirectTo": "imdb:tt7000999",
                "canonicalId": "imdb:tt7000999",
            })
        return res

    monkeypatch.setattr(writer_b, "_load_durable_catalog_shards_from_db", load_then_commit_late_redirect)
    writer_b.upsert_catalog_records([writer_b_rec])
    assert injected["done"] is True

    manifest = writer_b._catalog_col(db).document(sid).get().to_dict()
    assert alias_a.canonicalId not in manifest["records"]
    assert alias_a.canonicalId not in manifest["canonicalIds"]
    assert late_alias.canonicalId not in manifest["records"]
    assert late_alias.canonicalId not in manifest["canonicalIds"]
    assert sib_b.canonicalId in manifest["records"]
    assert keep_inline.canonicalId in manifest["records"]
    assert manifest["migratedToPerRecordDocs"] is False

    pool = writer_b._catalog_col(db).document("serving_pool").get().to_dict()
    pool_ids = {r["canonicalId"] for r in pool["records"]}
    assert alias_a.canonicalId not in pool_ids
    assert late_alias.canonicalId not in pool_ids
    assert {canonical_a.canonicalId, sib_b.canonicalId, keep_inline.canonicalId, writer_b_rec.canonicalId}.issubset(pool_ids)


def test_pass5_playback_migration_between_manifest_read_and_stream_not_lost(monkeypatch):
    from ei.v3_models import ProviderPresenceV3
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="pass5_mig_order", db_override=db)

    rec = CatalogRecordV3(
        canonicalId="imdb:tt7100001",
        mediaKey="moviebox:7101",
        providerId="moviebox",
        titleId="7101",
        title="Playback Migration Race",
        available=True,
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="7101",
                mediaKey="moviebox:7101",
                streamStatus="UNKNOWN",
            )
        },
    )
    sid = _shard_id_for_media_key(rec.canonicalId)
    repo._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [rec.canonicalId],
        "records": {rec.canonicalId: rec.model_dump(mode="json")},
    })

    # Track order of manifest read vs per-record stream and trigger playback migration in between.
    events: List[str] = []
    migrated_in_gap = {"done": False}
    orig_catalog_col = repo._catalog_col
    orig_records_col = repo._catalog_records_col

    class _RecordingDocRef:
        def __init__(self, inner):
            self._inner = inner

        def get(self, *args, **kwargs):
            events.append("manifest_get")
            return self._inner.get(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    class _RecordingCatalogCol:
        def __init__(self, inner):
            self._inner = inner

        def document(self, doc_id):
            doc = self._inner.document(doc_id)
            if doc_id == sid:
                return _RecordingDocRef(doc)
            return doc

        def __getattr__(self, name):
            return getattr(self._inner, name)

    class _RecordingSubCol:
        def __init__(self, inner):
            self._inner = inner

        def stream(self, *args, **kwargs):
            events.append("subcol_stream")
            if not migrated_in_gap["done"]:
                migrated_in_gap["done"] = True
                # Temporarily restore original methods so playback migration runs cleanly without recursion.
                repo._catalog_col = orig_catalog_col
                repo._catalog_records_col = orig_records_col
                try:
                    out = repo.record_provider_stream_outcome("moviebox", "7101", playable=True)
                    assert out is not None
                    assert out.providers["moviebox"].streamStatus == "PLAYABLE"
                finally:
                    repo._catalog_col = _wrapped_catalog_col
                    repo._catalog_records_col = _wrapped_records_col
            return self._inner.stream(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def _wrapped_catalog_col(db_arg):
        return _RecordingCatalogCol(orig_catalog_col(db_arg))

    def _wrapped_records_col(db_arg, shard_id):
        sub = orig_records_col(db_arg, shard_id)
        if shard_id == sid:
            return _RecordingSubCol(sub)
        return sub

    monkeypatch.setattr(repo, "_catalog_col", _wrapped_catalog_col)
    monkeypatch.setattr(repo, "_catalog_records_col", _wrapped_records_col)

    loaded, _reads = repo._load_durable_catalog_shards_from_db(db, [sid])
    assert migrated_in_gap["done"] is True
    assert events == ["manifest_get", "subcol_stream"]
    assert rec.canonicalId in loaded[sid].records
    assert loaded[sid].records[rec.canonicalId].providers["moviebox"].streamStatus == "PLAYABLE"
    assert loaded[sid].migratedToPerRecordDocs is True

    # Also verify inline entry survives even if subcollection stream yields nothing (migration after stream start).
    rec_inline_only = CatalogRecordV3(
        canonicalId="imdb:tt7100002",
        mediaKey="moviebox:7102",
        title="Still Inline During Stream",
        available=True,
    )
    sid2 = _shard_id_for_media_key(rec_inline_only.canonicalId)
    monkeypatch.setattr(repo, "_catalog_col", orig_catalog_col)
    monkeypatch.setattr(repo, "_catalog_records_col", orig_records_col)
    repo._catalog_col(db).document(sid2).set({
        "shardId": sid2,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [rec_inline_only.canonicalId],
        "records": {rec_inline_only.canonicalId: rec_inline_only.model_dump(mode="json")},
    })
    loaded2, _ = repo._load_durable_catalog_shards_from_db(db, [sid2])
    assert rec_inline_only.canonicalId in loaded2[sid2].records
    assert loaded2[sid2].migratedToPerRecordDocs is False


def test_pass5_cold_sqlite_scoring_index_and_hydration_include_inline_with_precedence_and_redirects():
    from ei.v3_models import ProviderPresenceV3
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass5_cold_sqlite"
    seed = EiV3Repository(prefix=prefix, db_override=db)

    rec_a_stale = CatalogRecordV3(
        canonicalId="imdb:tt7200001",
        mediaKey="moviebox:7201",
        title="Stale Inline A",
        available=True,
        providers={"moviebox": ProviderPresenceV3(providerId="moviebox", providerItemId="7201", mediaKey="moviebox:7201", streamStatus="UNKNOWN")},
    )
    rec_a_fresh = rec_a_stale.model_copy(update={
        "title": "Fresh Per-Record A",
        "providers": {"moviebox": ProviderPresenceV3(providerId="moviebox", providerItemId="7201", mediaKey="moviebox:7201", streamStatus="PLAYABLE")},
    })
    rec_b_inline = CatalogRecordV3(
        canonicalId="imdb:tt7200002",
        mediaKey="moviebox:7202",
        title="Inline Sibling B",
        available=True,
    )
    rec_c_alias = CatalogRecordV3(
        canonicalId="moviebox:7203",
        mediaKey="moviebox:7203",
        title="Redirected Inline Alias C",
        available=True,
    )
    sid = _shard_id_for_media_key(rec_a_stale.canonicalId)

    seed._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 3,
        "canonicalIds": ["alt_inline_b", rec_a_stale.canonicalId, rec_c_alias.canonicalId],
        "records": {
            rec_a_stale.canonicalId: rec_a_stale.model_dump(mode="json"),
            "alt_inline_b": rec_b_inline.model_dump(mode="json"),
            rec_c_alias.canonicalId: rec_c_alias.model_dump(mode="json"),
        },
    })
    seed._catalog_record_doc(db, sid, rec_a_fresh.canonicalId).set(rec_a_fresh.model_dump(mode="json"))
    seed._catalog_redirect_doc(db, rec_c_alias.canonicalId).set({
        "fromCanonicalId": rec_c_alias.canonicalId,
        "redirectTo": "imdb:tt7200099",
        "canonicalId": "imdb:tt7200099",
    })

    cold_reader = EiV3Repository(prefix=prefix, db_override=db)
    idx = cold_reader.get_catalog_scoring_index()
    assert idx is not None
    by_id = {e.canonicalId: e for e in idx}
    assert len(idx) == 2
    assert set(by_id.keys()) == {rec_a_fresh.canonicalId, rec_b_inline.canonicalId}
    assert by_id[rec_a_fresh.canonicalId].title == "Fresh Per-Record A"
    assert by_id[rec_a_fresh.canonicalId].hasPlayable is True
    assert by_id[rec_b_inline.canonicalId].title == "Inline Sibling B"
    assert rec_c_alias.canonicalId not in by_id

    # Hydration fallback retrieves inline record by raw key, canonicalId, or mediaKey,
    # and does not overwrite per-record doc A with stale inline A.
    hydrator = EiV3Repository(prefix=prefix, db_override=db)
    hydrated = hydrator.get_catalog_records_by_ids([
        rec_a_fresh.canonicalId,
        "alt_inline_b",
        rec_b_inline.canonicalId,
        rec_b_inline.mediaKey,
    ])
    assert hydrated[rec_a_fresh.canonicalId].title == "Fresh Per-Record A"
    assert hydrated["alt_inline_b"].canonicalId == rec_b_inline.canonicalId
    assert hydrated[rec_b_inline.canonicalId].title == "Inline Sibling B"
    assert hydrated[rec_b_inline.mediaKey].canonicalId == rec_b_inline.canonicalId

    # Entirely inline catalog yields non-empty scoring index on cold start.
    inline_prefix = "pass5_all_inline"
    inline_seed = EiV3Repository(prefix=inline_prefix, db_override=db)
    inline_seed._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [rec_b_inline.canonicalId],
        "records": {rec_b_inline.canonicalId: rec_b_inline.model_dump(mode="json")},
    })
    inline_reader = EiV3Repository(prefix=inline_prefix, db_override=db)
    inline_idx = inline_reader.get_catalog_scoring_index()
    assert inline_idx is not None
    assert [e.canonicalId for e in inline_idx] == [rec_b_inline.canonicalId]


def test_pass5_alternate_inline_key_deduplicates_by_canonical_id_and_media_key():
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass5_alt_inline_dedup"
    seed = EiV3Repository(prefix=prefix, db_override=db)

    rec_1_stale = CatalogRecordV3(
        canonicalId="imdb:tt7300001",
        mediaKey="moviebox:7301",
        title="Stale Alt Key CID",
        synopsis="Old",
        available=True,
    )
    rec_1_fresh = rec_1_stale.model_copy(update={"title": "Fresh Subdoc 1", "synopsis": "New"})

    sid = _shard_id_for_media_key(rec_1_fresh.canonicalId)
    rec_2_id = "imdb:tt7300002"
    for n in range(7300002, 7300300):
        cand = f"imdb:tt{n}"
        if _shard_id_for_media_key(cand) == sid:
            rec_2_id = cand
            break
    rec_2_stale = CatalogRecordV3(
        canonicalId="moviebox:7302",
        mediaKey="moviebox:7302",
        title="Stale Alt Key MediaKey",
        synopsis="Old MK",
        available=True,
    )
    rec_2_fresh = CatalogRecordV3(
        canonicalId=rec_2_id,
        mediaKey="moviebox:7302",
        title="Fresh Subdoc 2",
        synopsis="New MK",
        available=True,
    )

    seed._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 2,
        "canonicalIds": ["legacy_alt_cid", "legacy_alt_mk"],
        "records": {
            "legacy_alt_cid": rec_1_stale.model_dump(mode="json"),
            "legacy_alt_mk": rec_2_stale.model_dump(mode="json"),
        },
    })
    seed._catalog_record_doc(db, sid, rec_1_fresh.canonicalId).set(rec_1_fresh.model_dump(mode="json"))
    seed._catalog_record_doc(db, sid, rec_2_fresh.canonicalId).set(rec_2_fresh.model_dump(mode="json"))

    # _filter_remaining_inline_records drops alternate inline keys matching canonicalId or mediaKey.
    remaining = EiV3Repository._filter_remaining_inline_records(
        {
            "legacy_alt_cid": rec_1_stale.model_dump(mode="json"),
            "legacy_alt_mk": rec_2_stale.model_dump(mode="json"),
        },
        migrated_cids={rec_1_fresh.canonicalId, rec_2_fresh.canonicalId},
        removed_cids=set(),
        migrated_media_keys={rec_1_fresh.mediaKey, rec_2_fresh.mediaKey},
    )
    assert remaining == {}

    # _load_catalog_shards deduplicates cleanly and marks shard migrated.
    reader = EiV3Repository(prefix=prefix, db_override=db)
    loaded = reader._load_catalog_shards()
    assert set(loaded[sid].records.keys()) == {rec_1_fresh.canonicalId, rec_2_fresh.canonicalId}
    assert loaded[sid].records[rec_1_fresh.canonicalId].title == "Fresh Subdoc 1"
    assert loaded[sid].records[rec_2_fresh.canonicalId].title == "Fresh Subdoc 2"
    assert loaded[sid].migratedToPerRecordDocs is True

    # _load_durable_catalog_shards_from_db deduplicates cleanly and marks shard migrated.
    durable, _ = reader._load_durable_catalog_shards_from_db(db, [sid])
    assert set(durable[sid].records.keys()) == {rec_1_fresh.canonicalId, rec_2_fresh.canonicalId}
    assert durable[sid].migratedToPerRecordDocs is True

    # _load_sqlite_index deduplicates cleanly with per-record precedence.
    idx_reader = EiV3Repository(prefix=prefix, db_override=db)
    idx = idx_reader.get_catalog_scoring_index()
    assert idx is not None
    assert {e.canonicalId for e in idx} == {rec_1_fresh.canonicalId, rec_2_fresh.canonicalId}
    assert {e.canonicalId: e.title for e in idx} == {
        rec_1_fresh.canonicalId: "Fresh Subdoc 1",
        rec_2_fresh.canonicalId: "Fresh Subdoc 2",
    }

    # Unmigrated inline-only entry under alternate key normalizes under canonicalId and stays unmigrated.
    unmig_prefix = "pass5_alt_inline_unmig"
    unmig_seed = EiV3Repository(prefix=unmig_prefix, db_override=db)
    rec_3 = CatalogRecordV3(canonicalId="imdb:tt7300003", mediaKey="moviebox:7303", title="Unmigrated Alt", available=True)
    sid3 = _shard_id_for_media_key(rec_3.canonicalId)
    unmig_seed._catalog_col(db).document(sid3).set({
        "shardId": sid3,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": ["unmig_alt_key"],
        "records": {"unmig_alt_key": rec_3.model_dump(mode="json")},
    })
    unmig_reader = EiV3Repository(prefix=unmig_prefix, db_override=db)
    unmig_loaded = unmig_reader._load_catalog_shards()
    assert set(unmig_loaded[sid3].records.keys()) == {rec_3.canonicalId}
    assert "unmig_alt_key" not in unmig_loaded[sid3].records
    assert unmig_loaded[sid3].migratedToPerRecordDocs is False


def test_pass6_lookup_catalog_redirects_and_migrate_match_by_doc_id_when_get_all_reordered(monkeypatch):
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="pass6_reordered_get_all", db_override=db)

    # Create a redirect only for key_b (with no fromCanonicalId field so snap.id matching is exercised).
    key_a = "moviebox:p6_key_a"
    key_b = "moviebox:p6_key_b"
    repo._catalog_redirect_doc(db, key_b).set({
        "redirectTo": "imdb:tt8000099",
        "canonicalId": "imdb:tt8000099",
    })

    orig_get_all = db.get_all

    def reversed_get_all(refs):
        return list(reversed(list(orig_get_all(refs))))

    monkeypatch.setattr(db, "get_all", reversed_get_all)

    redir_map, reads = repo._lookup_catalog_redirects(db, [key_a, key_b])
    assert reads == 2
    assert key_a not in redir_map
    assert redir_map[key_b] == "imdb:tt8000099"

    # Also verify migrate_legacy_catalog_shards uses snapshot doc ID, not list index.
    rec = CatalogRecordV3(canonicalId="imdb:tt8000101", mediaKey="moviebox:p6_mig", title="Reordered Shard", available=True)
    real_sid = _shard_id_for_media_key(rec.canonicalId)
    repo._catalog_col(db).document(real_sid).set({
        "shardId": real_sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [rec.canonicalId],
        "records": {rec.canonicalId: rec.model_dump(mode="json")},
    })
    res = repo.migrate_legacy_catalog_shards()
    assert res["migratedShards"] == 1
    assert res["migratedRecords"] == 1
    migrated_doc = repo._catalog_record_doc(db, real_sid, rec.canonicalId).get()
    assert migrated_doc.exists is True
    assert migrated_doc.to_dict()["title"] == "Reordered Shard"


def test_pass6_over_400_inline_keys_concurrent_redirect_gen_retries_and_excludes_alias(monkeypatch):
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass6_over400_redir"
    writer_a = EiV3Repository(prefix=prefix, db_override=db)
    writer_b = EiV3Repository(prefix=prefix, db_override=db)

    # First verify _apply_catalog_tx does NOT bump _redirect_meta when no redirects are written,
    # and DOES bump _redirect_meta atomically when >=1 redirect is written.
    base_rec = CatalogRecordV3(canonicalId="moviebox:p6_meta_1", mediaKey="moviebox:p6_meta_1", title="Meta Test", available=True)
    writer_a.upsert_catalog_records([base_rec])
    meta_snap = writer_a._catalog_redirect_meta_doc(db).get()
    assert (meta_snap.to_dict() or {}).get("redirectGeneration", 0) == 0 if meta_snap.exists else True

    upgraded_rec = CatalogRecordV3(canonicalId="imdb:tt8100001", mediaKey="moviebox:p6_meta_1", title="Meta Upgraded", available=True)
    writer_a.upsert_catalog_records([upgraded_rec])
    meta_snap_after = writer_a._catalog_redirect_meta_doc(db).get()
    assert meta_snap_after.exists is True
    assert meta_snap_after.to_dict()["redirectGeneration"] == 1

    # Find 410 distinct canonicalIds on the same shard.
    target_sid = _shard_id_for_media_key("imdb:tt8101000")
    same_shard_ids: List[str] = []
    for n in range(8101000, 8110000):
        cand = f"imdb:tt{n}"
        if _shard_id_for_media_key(cand) == target_sid:
            same_shard_ids.append(cand)
            if len(same_shard_ids) >= 412:
                break
    assert len(same_shard_ids) == 412

    inline_ids = same_shard_ids[:410]
    checked_late_alias = inline_ids[-1]  # well past index 400
    writer_b_id = same_shard_ids[410]
    extra_target_id = same_shard_ids[411]

    inline_records = {}
    for idx, cid in enumerate(inline_ids):
        rec = CatalogRecordV3(
            canonicalId=cid,
            mediaKey=f"moviebox:p6_bulk_{idx}",
            title=f"Bulk Title {idx}",
            available=True,
        )
        inline_records[cid] = rec.model_dump(mode="json")

    writer_b._catalog_col(db).document(target_sid).set({
        "shardId": target_sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": len(inline_ids),
        "canonicalIds": list(inline_ids),
        "records": inline_records,
    })

    # Inject a concurrent redirect for the 410th inline key (past the old 400-key cap) AND bump
    # _redirect_meta after the first durable load, verifying retry reloads & strips the alias.
    orig_load_durable = writer_b._load_durable_catalog_shards_from_db
    load_calls = {"count": 0}

    def load_then_bump_once(*args, **kwargs):
        res = orig_load_durable(*args, **kwargs)
        load_calls["count"] += 1
        if load_calls["count"] == 1:
            writer_a._catalog_redirect_doc(db, checked_late_alias).set({
                "fromCanonicalId": checked_late_alias,
                "redirectTo": extra_target_id,
                "canonicalId": extra_target_id,
            })
            writer_a._catalog_redirect_meta_doc(db).set({"redirectGeneration": 2}, merge=False)
        return res

    monkeypatch.setattr(writer_b, "_load_durable_catalog_shards_from_db", load_then_bump_once)
    writer_b.upsert_catalog_records([
        CatalogRecordV3(canonicalId=writer_b_id, mediaKey="moviebox:p6_wb_new", title="Writer B New", available=True)
    ])
    assert load_calls["count"] == 2

    manifest = writer_b._catalog_col(db).document(target_sid).get().to_dict()
    assert checked_late_alias not in manifest["records"]
    assert checked_late_alias not in manifest["canonicalIds"]
    assert inline_ids[0] in manifest["records"]
    assert writer_b_id in manifest["canonicalIds"]

    pool = writer_b._catalog_col(db).document("serving_pool").get().to_dict()
    pool_ids = {r["canonicalId"] for r in pool["records"]}
    assert checked_late_alias not in pool_ids
    assert writer_b_id in pool_ids

    # Exhausted retries (3 consecutive redirectGeneration bumps) must NEVER publish unchecked entries
    # and must invalidate catalog, serving-pool, and scoring-index caches.
    exhaust_prefix = "pass6_exhaust_retries"
    ex_repo = EiV3Repository(prefix=exhaust_prefix, db_override=db)
    ex_id = same_shard_ids[410]
    ex_rec = CatalogRecordV3(canonicalId=ex_id, mediaKey="moviebox:p6_ex", title="Exhaust Retry", available=True)
    ex_repo._scoring_index = []
    ex_repo._scoring_index_exp = 999999999.0
    ex_repo._catalog_cache_exp = 999999999.0
    ex_repo._serving_pool_cache_exp = 999999999.0

    orig_ex_load = ex_repo._load_durable_catalog_shards_from_db
    ex_calls = {"count": 0}

    def load_then_always_bump(*args, **kwargs):
        res = orig_ex_load(*args, **kwargs)
        ex_calls["count"] += 1
        ex_repo._catalog_redirect_meta_doc(db).set({"redirectGeneration": 100 + ex_calls["count"]}, merge=False)
        return res

    monkeypatch.setattr(ex_repo, "_load_durable_catalog_shards_from_db", load_then_always_bump)
    ex_repo.upsert_catalog_records([ex_rec])
    assert ex_calls["count"] == 3
    assert ex_repo._catalog_col(db).document(target_sid).get().exists is False
    assert ex_repo._catalog_col(db).document("serving_pool").get().exists is False
    assert ex_repo._catalog_cache_exp == 0.0
    assert ex_repo._serving_pool_cache_exp == 0.0
    assert ex_repo._scoring_index is None
    assert ex_repo._scoring_index_exp == 0.0


def test_pass6_self_redirecting_mediakey_revalidated_in_tx_before_publish(monkeypatch):
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass6_self_redir_reval"
    writer_a = EiV3Repository(prefix=prefix, db_override=db)
    writer_b = EiV3Repository(prefix=prefix, db_override=db)

    sid = _shard_id_for_media_key("imdb:tt8200001")
    same_shard_ids: List[str] = []
    for n in range(8200001, 8200500):
        cand = f"imdb:tt{n}"
        if _shard_id_for_media_key(cand) == sid:
            same_shard_ids.append(cand)
            if len(same_shard_ids) >= 3:
                break
    assert len(same_shard_ids) == 3
    self_cid, keep_cid, writer_b_cid = same_shard_ids

    self_rec = CatalogRecordV3(
        canonicalId=self_cid,
        mediaKey="moviebox:p6_self_mk",
        title="Initially Self Redirected",
        available=True,
    )
    keep_rec = CatalogRecordV3(
        canonicalId=keep_cid,
        mediaKey="moviebox:p6_keep_mk",
        title="Unaffected Sibling",
        available=True,
    )
    writer_b._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 2,
        "canonicalIds": [self_cid, keep_cid],
        "lookupIndex": {self_rec.mediaKey: self_cid, keep_rec.mediaKey: keep_cid},
        "records": {
            self_cid: self_rec.model_dump(mode="json"),
            keep_cid: keep_rec.model_dump(mode="json"),
        },
    })
    # Initially mediaKey redirects to its own canonicalId (so _load_durable_catalog_shards_from_db keeps it).
    writer_a._catalog_redirect_doc(db, self_rec.mediaKey).set({
        "fromCanonicalId": self_rec.mediaKey,
        "redirectTo": self_cid,
        "canonicalId": self_cid,
    })

    # Between load and _tx_pub_manifest, retarget the previously observed self-redirecting mediaKey
    # to a DIFFERENT canonicalId (without even bumping _redirect_meta).
    orig_load = writer_b._load_durable_catalog_shards_from_db
    swapped = {"done": False}

    def load_then_retarget(*args, **kwargs):
        res = orig_load(*args, **kwargs)
        if not swapped["done"]:
            swapped["done"] = True
            writer_a._catalog_redirect_doc(db, self_rec.mediaKey).set({
                "fromCanonicalId": self_rec.mediaKey,
                "redirectTo": "imdb:tt8299999",
                "canonicalId": "imdb:tt8299999",
            })
        return res

    monkeypatch.setattr(writer_b, "_load_durable_catalog_shards_from_db", load_then_retarget)
    writer_b.upsert_catalog_records([
        CatalogRecordV3(canonicalId=writer_b_cid, mediaKey="moviebox:p6_wb_self", title="Writer B", available=True)
    ])
    assert swapped["done"] is True

    manifest = writer_b._catalog_col(db).document(sid).get().to_dict()
    assert self_cid not in manifest["records"]
    assert self_cid not in manifest["canonicalIds"]
    assert manifest.get("lookupIndex", {}).get(self_rec.mediaKey) != self_cid
    assert keep_cid in manifest["records"]
    assert manifest["recordCount"] == 2  # keep_cid + writer_b_cid

    pool = writer_b._catalog_col(db).document("serving_pool").get().to_dict()
    pool_ids = {r["canonicalId"] for r in pool["records"]}
    assert self_cid not in pool_ids
    assert {keep_cid, writer_b_cid}.issubset(pool_ids)


def test_pass6_sqlite_hydration_rejects_or_follows_redirects_and_prefers_per_record():
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass6_sqlite_hydration"
    seed = EiV3Repository(prefix=prefix, db_override=db)

    stale_redir_missing = CatalogRecordV3(
        canonicalId="moviebox:p6_redir_missing",
        mediaKey="moviebox:p6_redir_missing",
        title="Stale Redirected Missing Target",
        available=True,
    )
    stale_cycle_a = CatalogRecordV3(
        canonicalId="moviebox:p6_cycle_a",
        mediaKey="moviebox:p6_cycle_a",
        title="Stale Cycle A",
        available=True,
    )
    stale_chain_alias = CatalogRecordV3(
        canonicalId="moviebox:p6_chain_alias",
        mediaKey="moviebox:p6_chain_alias",
        title="Stale Chain Alias",
        available=True,
    )
    fresh_chain_target = CatalogRecordV3(
        canonicalId="imdb:tt8300001",
        mediaKey="moviebox:p6_chain_alias",
        title="Fresh Chain Target",
        available=True,
    )
    stale_inline_with_pr = CatalogRecordV3(
        canonicalId="imdb:tt8300002",
        mediaKey="moviebox:p6_mk_pr",
        title="Stale Inline With Per-Record",
        available=True,
    )
    fresh_pr_same_mk = CatalogRecordV3(
        canonicalId="imdb:tt8300003",
        mediaKey="moviebox:p6_mk_pr",
        title="Fresh Per-Record Same MediaKey",
        available=True,
    )
    stale_mk_redir = CatalogRecordV3(
        canonicalId="imdb:tt8300004",
        mediaKey="moviebox:p6_mk_redir",
        title="Stale Inline Redirected MediaKey",
        available=True,
    )

    sid = _shard_id_for_media_key(stale_redir_missing.canonicalId)
    seed._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 5,
        "canonicalIds": [
            stale_redir_missing.canonicalId,
            stale_cycle_a.canonicalId,
            stale_chain_alias.canonicalId,
            "alt_raw_key_pr",
            stale_mk_redir.canonicalId,
        ],
        "records": {
            stale_redir_missing.canonicalId: stale_redir_missing.model_dump(mode="json"),
            stale_cycle_a.canonicalId: stale_cycle_a.model_dump(mode="json"),
            stale_chain_alias.canonicalId: stale_chain_alias.model_dump(mode="json"),
            "alt_raw_key_pr": stale_inline_with_pr.model_dump(mode="json"),
            stale_mk_redir.canonicalId: stale_mk_redir.model_dump(mode="json"),
        },
    })

    # Redirect to missing target
    seed._catalog_redirect_doc(db, stale_redir_missing.canonicalId).set({
        "fromCanonicalId": stale_redir_missing.canonicalId,
        "redirectTo": "imdb:tt8399999",
        "canonicalId": "imdb:tt8399999",
    })
    # Redirect cycle A -> B -> A
    seed._catalog_redirect_doc(db, stale_cycle_a.canonicalId).set({
        "fromCanonicalId": stale_cycle_a.canonicalId,
        "redirectTo": "moviebox:p6_cycle_b",
        "canonicalId": "moviebox:p6_cycle_b",
    })
    seed._catalog_redirect_doc(db, "moviebox:p6_cycle_b").set({
        "fromCanonicalId": "moviebox:p6_cycle_b",
        "redirectTo": stale_cycle_a.canonicalId,
        "canonicalId": stale_cycle_a.canonicalId,
    })
    # Redirect chain alias -> mid -> fresh_chain_target
    seed._catalog_redirect_doc(db, stale_chain_alias.canonicalId).set({
        "fromCanonicalId": stale_chain_alias.canonicalId,
        "redirectTo": "moviebox:p6_chain_mid",
        "canonicalId": "moviebox:p6_chain_mid",
    })
    seed._catalog_redirect_doc(db, "moviebox:p6_chain_mid").set({
        "fromCanonicalId": "moviebox:p6_chain_mid",
        "redirectTo": fresh_chain_target.canonicalId,
        "canonicalId": fresh_chain_target.canonicalId,
    })
    seed._catalog_record_doc(
        db, _shard_id_for_media_key(fresh_chain_target.canonicalId), fresh_chain_target.canonicalId
    ).set(fresh_chain_target.model_dump(mode="json"))

    # Per-record doc matching ONLY mediaKey of alt_raw_key_pr inline record
    seed._catalog_record_doc(
        db, _shard_id_for_media_key(fresh_pr_same_mk.canonicalId), fresh_pr_same_mk.canonicalId
    ).set(fresh_pr_same_mk.model_dump(mode="json"))

    # Redirected mediaKey pointing to unrelated missing canonical
    seed._catalog_redirect_doc(db, stale_mk_redir.mediaKey).set({
        "fromCanonicalId": stale_mk_redir.mediaKey,
        "redirectTo": "imdb:tt8388888",
        "canonicalId": "imdb:tt8388888",
    })

    hydrator = EiV3Repository(prefix=prefix, db_override=db)
    out = hydrator.get_catalog_records_by_ids([
        stale_redir_missing.canonicalId,
        stale_cycle_a.canonicalId,
        stale_chain_alias.canonicalId,
        "alt_raw_key_pr",
        stale_inline_with_pr.canonicalId,
        stale_mk_redir.canonicalId,
    ])

    assert stale_redir_missing.canonicalId not in out
    assert stale_redir_missing.canonicalId not in hydrator._point_record_cache
    assert stale_cycle_a.canonicalId not in out
    assert stale_cycle_a.canonicalId not in hydrator._point_record_cache
    assert stale_mk_redir.canonicalId not in out
    assert stale_mk_redir.canonicalId not in hydrator._point_record_cache

    assert out[stale_chain_alias.canonicalId].canonicalId == fresh_chain_target.canonicalId
    assert out[stale_chain_alias.canonicalId].title == "Fresh Chain Target"
    assert stale_chain_alias.canonicalId not in hydrator._point_record_cache
    assert fresh_chain_target.canonicalId in hydrator._point_record_cache

    assert out["alt_raw_key_pr"].canonicalId == fresh_pr_same_mk.canonicalId
    assert out["alt_raw_key_pr"].title == "Fresh Per-Record Same MediaKey"
    assert out[stale_inline_with_pr.canonicalId].title == "Fresh Per-Record Same MediaKey"
    assert stale_inline_with_pr.canonicalId not in hydrator._point_record_cache


def test_pass6_sqlite_scoring_index_and_hydration_use_single_read_tx(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from ei.v3_repository import _shard_id_for_media_key

    db_path = str(tmp_path / "pass6_read_tx.db")
    db = SqliteFirestoreClient(db_path)
    try:
        prefix = "pass6_wal_snapshot"
        seed = EiV3Repository(prefix=prefix, db_override=db)
        rec_a = CatalogRecordV3(canonicalId="imdb:tt8400001", mediaKey="moviebox:p6_wal_a", title="Inline Before Mig", available=True)
        sid = _shard_id_for_media_key(rec_a.canonicalId)
        seed._catalog_col(db).document(sid).set({
            "shardId": sid,
            "schemaVersion": 3,
            "version": 1,
            "migratedToPerRecordDocs": False,
            "recordCount": 1,
            "canonicalIds": [rec_a.canonicalId],
            "records": {rec_a.canonicalId: rec_a.model_dump(mode="json")},
        })

        orig_read_tx = db.sql_read_tx
        tx_entries = {"count": 0}
        concurrent_migrated = {"done": False}

        class _SnapshotSpyConn:
            def __init__(self, inner):
                self._inner = inner

            def execute(self, sql, params=()):
                res = self._inner.execute(sql, params)
                # After the first SELECT pins the WAL snapshot, perform a concurrent migration
                # (writing per-record doc + removing inline from manifest) on a separate writer tx.
                if not concurrent_migrated["done"] and "FROM lb_docs" in sql:
                    concurrent_migrated["done"] = True
                    rec_b = rec_a.model_copy(update={"title": "Migrated Concurrently"})
                    seed._catalog_record_doc(db, sid, rec_b.canonicalId).set(rec_b.model_dump(mode="json"))
                    seed._catalog_col(db).document(sid).set({
                        "shardId": sid,
                        "schemaVersion": 3,
                        "version": 2,
                        "migratedToPerRecordDocs": True,
                        "recordCount": 1,
                        "canonicalIds": [rec_b.canonicalId],
                        "records": {},
                    })
                return res

        @contextmanager
        def spy_read_tx():
            tx_entries["count"] += 1
            with orig_read_tx() as conn:
                yield _SnapshotSpyConn(conn)

        monkeypatch.setattr(db, "sql_read_tx", spy_read_tx)

        # Scoring index sees ONE consistent snapshot (the inline record) inside a single read tx.
        idx_reader = EiV3Repository(prefix=prefix, db_override=db)
        idx = idx_reader.get_catalog_scoring_index()
        assert tx_entries["count"] == 1
        assert concurrent_migrated["done"] is True
        assert idx is not None
        assert [e.canonicalId for e in idx] == [rec_a.canonicalId]
        assert idx[0].title == "Inline Before Mig"

        # Reset DB state for hydration single-read-tx snapshot check.
        tx_entries["count"] = 0
        concurrent_migrated["done"] = False
        seed._catalog_record_doc(db, sid, rec_a.canonicalId).delete()
        seed._catalog_col(db).document(sid).set({
            "shardId": sid,
            "schemaVersion": 3,
            "version": 3,
            "migratedToPerRecordDocs": False,
            "recordCount": 1,
            "canonicalIds": [rec_a.canonicalId],
            "records": {rec_a.canonicalId: rec_a.model_dump(mode="json")},
        })

        hydrator = EiV3Repository(prefix=prefix, db_override=db)
        hydrated = hydrator.get_catalog_records_by_ids([rec_a.canonicalId])
        assert tx_entries["count"] == 1
        assert concurrent_migrated["done"] is True
        assert rec_a.canonicalId in hydrated
        assert hydrated[rec_a.canonicalId].title == "Inline Before Mig"
    finally:
        db.close()


def test_pass6_per_record_raw_doc_id_deduplicates_inline_entries_across_loaders():
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass6_raw_doc_id_dedup"
    seed = EiV3Repository(prefix=prefix, db_override=db)

    inline_stale = CatalogRecordV3(
        canonicalId="imdb:tt8500001",
        mediaKey="moviebox:p6_raw_old",
        title="Stale Inline Under Shared Raw ID",
        available=True,
    )
    per_record_fresh = CatalogRecordV3(
        canonicalId="imdb:tt8500002",
        mediaKey="moviebox:p6_raw_new",
        title="Fresh Per-Record With Different Payload IDs",
        available=True,
    )
    raw_doc_id = "legacy_shared_raw_doc_id"
    sid = _shard_id_for_media_key(per_record_fresh.canonicalId)

    seed._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [raw_doc_id],
        "records": {raw_doc_id: inline_stale.model_dump(mode="json")},
    })
    # Store per-record doc under raw_doc_id with completely different payload canonicalId & mediaKey.
    seed._catalog_records_col(db, sid).document(raw_doc_id).set(per_record_fresh.model_dump(mode="json"))

    # 1. _filter_remaining_inline_records drops inline entry matching raw_doc_id.
    rem = EiV3Repository._filter_remaining_inline_records(
        {raw_doc_id: inline_stale.model_dump(mode="json")},
        migrated_cids={raw_doc_id},
        removed_cids=set(),
    )
    assert rem == {}

    # 2. _load_catalog_shards deduplicates by raw snapshot ID.
    reader_shards = EiV3Repository(prefix=prefix, db_override=db)
    loaded = reader_shards._load_catalog_shards()
    assert list(loaded[sid].records.keys()) == [per_record_fresh.canonicalId]
    assert loaded[sid].records[per_record_fresh.canonicalId].title == "Fresh Per-Record With Different Payload IDs"
    assert loaded[sid].migratedToPerRecordDocs is True

    # 3. _load_durable_catalog_shards_from_db deduplicates by raw snapshot ID and exports it in per_record_cids_out.
    pr_cids_out: Dict[str, Any] = {}
    durable, _ = reader_shards._load_durable_catalog_shards_from_db(db, [sid], per_record_cids_out=pr_cids_out)
    assert list(durable[sid].records.keys()) == [per_record_fresh.canonicalId]
    assert durable[sid].migratedToPerRecordDocs is True
    assert raw_doc_id in pr_cids_out[sid]

    # 4. SQLite scoring index deduplicates by raw doc_id.
    reader_idx = EiV3Repository(prefix=prefix, db_override=db)
    idx = reader_idx.get_catalog_scoring_index()
    assert idx is not None
    assert [e.canonicalId for e in idx] == [per_record_fresh.canonicalId]
    assert idx[0].title == "Fresh Per-Record With Different Payload IDs"

    # 5. SQLite hydration prefers the per-record doc over stale inline under raw_doc_id.
    hydrator = EiV3Repository(prefix=prefix, db_override=db)
    hydrated = hydrator.get_catalog_records_by_ids([raw_doc_id, inline_stale.canonicalId])
    assert hydrated[raw_doc_id].canonicalId == per_record_fresh.canonicalId
    assert hydrated[raw_doc_id].title == "Fresh Per-Record With Different Payload IDs"
    assert hydrated[inline_stale.canonicalId].canonicalId == per_record_fresh.canonicalId
    assert hydrated[inline_stale.canonicalId].title == "Fresh Per-Record With Different Payload IDs"
    assert inline_stale.canonicalId not in hydrator._point_record_cache


def test_pass7_pool_tx_aborts_and_retries_on_redirect_gen_change_and_exhaustion_invalidates_caches(monkeypatch):
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass7_pool_redir_guard"
    writer_a = EiV3Repository(prefix=prefix, db_override=db)
    writer_b = EiV3Repository(prefix=prefix, db_override=db)

    sid = _shard_id_for_media_key("imdb:tt9100001")
    same_shard_ids: List[str] = []
    for n in range(9100001, 9100500):
        cand = f"imdb:tt{n}"
        if _shard_id_for_media_key(cand) == sid:
            same_shard_ids.append(cand)
            if len(same_shard_ids) >= 4:
                break
    assert len(same_shard_ids) == 4
    alias_cid, keep_cid, new_cid, target_cid = same_shard_ids

    alias_rec = CatalogRecordV3(canonicalId=alias_cid, mediaKey="moviebox:p7_alias", title="Soon Retired", available=True)
    keep_rec = CatalogRecordV3(canonicalId=keep_cid, mediaKey="moviebox:p7_keep", title="Keep Me", available=True)
    writer_b._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 2,
        "canonicalIds": [alias_cid, keep_cid],
        "records": {
            alias_cid: alias_rec.model_dump(mode="json"),
            keep_cid: keep_rec.model_dump(mode="json"),
        },
    })

    # Inject a redirect + redirectGeneration bump RIGHT after the manifest tx commits
    # and BEFORE _tx_pub_pool runs.
    orig_build_pool = writer_b._build_serving_pool_payload
    build_calls = {"count": 0}

    def build_then_bump_once(shards_map):
        res = orig_build_pool(shards_map)
        build_calls["count"] += 1
        if build_calls["count"] == 1:
            writer_a._catalog_redirect_doc(db, alias_cid).set({
                "fromCanonicalId": alias_cid,
                "redirectTo": target_cid,
                "canonicalId": target_cid,
            })
            writer_a._catalog_redirect_meta_doc(db).set({"redirectGeneration": 1}, merge=False)
        return res

    monkeypatch.setattr(writer_b, "_build_serving_pool_payload", build_then_bump_once)
    writer_b.upsert_catalog_records([
        CatalogRecordV3(canonicalId=new_cid, mediaKey="moviebox:p7_new", title="New Rec", available=True)
    ])

    assert build_calls["count"] == 2
    manifest = writer_b._catalog_col(db).document(sid).get().to_dict()
    assert alias_cid not in manifest["records"]
    assert alias_cid not in manifest["canonicalIds"]
    assert manifest["publishGeneration"] == 2

    pool = writer_b._catalog_col(db).document("serving_pool").get().to_dict()
    pool_ids = {r["canonicalId"] for r in pool["records"]}
    assert alias_cid not in pool_ids
    assert {keep_cid, new_cid}.issubset(pool_ids)
    assert pool["publishGeneration"] == 2

    # Exhausting retries inside _tx_pub_pool must NOT write a stale pool and must invalidate all caches.
    ex_prefix = "pass7_pool_exhaust"
    ex_repo = EiV3Repository(prefix=ex_prefix, db_override=db)
    ex_repo._scoring_index = []
    ex_repo._scoring_index_exp = 999999999.0
    ex_repo._catalog_cache_exp = 999999999.0
    ex_repo._serving_pool_cache_exp = 999999999.0

    orig_ex_build = ex_repo._build_serving_pool_payload
    ex_calls = {"count": 0}

    def build_then_always_bump(shards_map):
        res = orig_ex_build(shards_map)
        ex_calls["count"] += 1
        ex_repo._catalog_redirect_meta_doc(db).set({"redirectGeneration": 50 + ex_calls["count"]}, merge=False)
        return res

    monkeypatch.setattr(ex_repo, "_build_serving_pool_payload", build_then_always_bump)
    ex_repo.upsert_catalog_records([
        CatalogRecordV3(canonicalId=new_cid, mediaKey="moviebox:p7_ex", title="Ex Rec", available=True)
    ])
    assert ex_calls["count"] == 3
    assert ex_repo._catalog_col(db).document("serving_pool").get().exists is False
    assert ex_repo._catalog_cache_exp == 0.0
    assert ex_repo._serving_pool_cache_exp == 0.0
    assert ex_repo._scoring_index is None
    assert ex_repo._scoring_index_exp == 0.0


def test_pass7_retry_bumps_publish_generation_and_rewrites_already_published_shard_manifest(monkeypatch):
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass7_retry_rewrites_shard_a"
    writer_a = EiV3Repository(prefix=prefix, db_override=db)
    writer_b = EiV3Repository(prefix=prefix, db_override=db)

    # Pick two distinct shards A < B and IDs belonging to each.
    by_shard: Dict[str, List[str]] = {}
    for n in range(9200001, 9202000):
        cand = f"imdb:tt{n}"
        s = _shard_id_for_media_key(cand)
        by_shard.setdefault(s, [])
        if len(by_shard[s]) < 3:
            by_shard[s].append(cand)
    sorted_sids = sorted(s for s, ids in by_shard.items() if len(ids) >= 3)
    assert len(sorted_sids) >= 2
    sid_a, sid_b = sorted_sids[0], sorted_sids[1]
    a_alias, a_new, a_target = by_shard[sid_a][:3]
    b_new = by_shard[sid_b][0]

    # Seed shard A with inline a_alias.
    a_alias_rec = CatalogRecordV3(canonicalId=a_alias, mediaKey="moviebox:p7_a_alias", title="Shard A Alias", available=True)
    writer_b._catalog_col(db).document(sid_a).set({
        "shardId": sid_a,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [a_alias],
        "records": {a_alias: a_alias_rec.model_dump(mode="json")},
    })

    # Intercept _run_db_tx: right after shard A's manifest tx succeeds on attempt 1,
    # retire a_alias and bump redirectGeneration so shard B detects redirect_gen_mismatch.
    orig_run_db_tx = writer_b._run_db_tx
    injected = {"done": False}
    shard_a_gens: List[int] = []

    def spy_run_db_tx(db_arg, fb_arg, fn):
        res = orig_run_db_tx(db_arg, fb_arg, fn)
        snap_a = writer_b._catalog_col(db).document(sid_a).get()
        if snap_a.exists:
            g_a = int((snap_a.to_dict() or {}).get("publishGeneration") or 0)
            if g_a > 0 and (not shard_a_gens or shard_a_gens[-1] != g_a):
                shard_a_gens.append(g_a)
                if not injected["done"]:
                    injected["done"] = True
                    # Attempt 1 just wrote shard A with a_alias still present.
                    assert a_alias in (snap_a.to_dict() or {}).get("records", {})
                    writer_a._catalog_redirect_doc(db, a_alias).set({
                        "fromCanonicalId": a_alias,
                        "redirectTo": a_target,
                        "canonicalId": a_target,
                    })
                    writer_a._catalog_redirect_meta_doc(db).set({"redirectGeneration": 1}, merge=False)
        return res

    monkeypatch.setattr(writer_b, "_run_db_tx", spy_run_db_tx)
    writer_b.upsert_catalog_records([
        CatalogRecordV3(canonicalId=a_new, mediaKey="moviebox:p7_a_new", title="Shard A New", available=True),
        CatalogRecordV3(canonicalId=b_new, mediaKey="moviebox:p7_b_new", title="Shard B New", available=True),
    ])

    assert injected["done"] is True
    assert len(shard_a_gens) == 2
    assert shard_a_gens[1] > shard_a_gens[0]

    manifest_a = writer_b._catalog_col(db).document(sid_a).get().to_dict()
    assert a_alias not in manifest_a["records"]
    assert a_alias not in manifest_a["canonicalIds"]
    assert a_new in manifest_a["canonicalIds"]
    assert manifest_a["publishGeneration"] == shard_a_gens[1]

    pool = writer_b._catalog_col(db).document("serving_pool").get().to_dict()
    pool_ids = {r["canonicalId"] for r in pool["records"]}
    assert a_alias not in pool_ids
    assert {a_new, b_new}.issubset(pool_ids)


def test_pass7_sqlite_hydration_follows_redirect_to_inline_only_target_and_rejects_stale_chains():
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass7_inline_target"
    seed = EiV3Repository(prefix=prefix, db_override=db)

    inline_target = CatalogRecordV3(
        canonicalId="imdb:tt9300001",
        mediaKey="moviebox:p7_inline_tgt",
        title="Valid Inline Only Target",
        available=True,
    )
    stale_inline_target = CatalogRecordV3(
        canonicalId="imdb:tt9300002",
        mediaKey="moviebox:p7_stale_tgt_mk",
        title="Inline Target With Redirected MediaKey",
        available=True,
    )
    cycle_inline_target = CatalogRecordV3(
        canonicalId="imdb:tt9300003",
        mediaKey="moviebox:p7_cycle_tgt_mk",
        title="Cycled Inline Target",
        available=True,
    )
    sid = _shard_id_for_media_key(inline_target.canonicalId)
    seed._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 3,
        "canonicalIds": [inline_target.canonicalId, stale_inline_target.canonicalId, cycle_inline_target.canonicalId],
        "records": {
            inline_target.canonicalId: inline_target.model_dump(mode="json"),
            stale_inline_target.canonicalId: stale_inline_target.model_dump(mode="json"),
            cycle_inline_target.canonicalId: cycle_inline_target.model_dump(mode="json"),
        },
    })

    # Valid redirect A -> inline_target (no per-record doc exists for inline_target).
    seed._catalog_redirect_doc(db, "moviebox:p7_req_a").set({
        "fromCanonicalId": "moviebox:p7_req_a",
        "redirectTo": inline_target.canonicalId,
        "canonicalId": inline_target.canonicalId,
    })
    # Redirect C -> stale_inline_target, whose mediaKey redirects to missing target.
    seed._catalog_redirect_doc(db, "moviebox:p7_req_c").set({
        "fromCanonicalId": "moviebox:p7_req_c",
        "redirectTo": stale_inline_target.canonicalId,
        "canonicalId": stale_inline_target.canonicalId,
    })
    seed._catalog_redirect_doc(db, stale_inline_target.mediaKey).set({
        "fromCanonicalId": stale_inline_target.mediaKey,
        "redirectTo": "imdb:tt9399999",
        "canonicalId": "imdb:tt9399999",
    })
    # Cycled chain E -> cycle_inline_target -> E.
    seed._catalog_redirect_doc(db, "moviebox:p7_req_e").set({
        "fromCanonicalId": "moviebox:p7_req_e",
        "redirectTo": cycle_inline_target.canonicalId,
        "canonicalId": cycle_inline_target.canonicalId,
    })
    seed._catalog_redirect_doc(db, cycle_inline_target.canonicalId).set({
        "fromCanonicalId": cycle_inline_target.canonicalId,
        "redirectTo": "moviebox:p7_req_e",
        "canonicalId": "moviebox:p7_req_e",
    })

    hydrator = EiV3Repository(prefix=prefix, db_override=db)
    out = hydrator.get_catalog_records_by_ids(["moviebox:p7_req_a", "moviebox:p7_req_c", "moviebox:p7_req_e"])

    assert out["moviebox:p7_req_a"].canonicalId == inline_target.canonicalId
    assert out["moviebox:p7_req_a"].title == "Valid Inline Only Target"
    assert "moviebox:p7_req_a" not in hydrator._point_record_cache
    assert inline_target.canonicalId in hydrator._point_record_cache

    assert "moviebox:p7_req_c" not in out
    assert "moviebox:p7_req_e" not in out


def test_pass7_sqlite_hydration_does_not_cache_redirected_inline_alias_key():
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass7_no_cache_redir_alias"
    seed = EiV3Repository(prefix=prefix, db_override=db)

    alias_key = "moviebox:p7_alias_key"
    rec_b = CatalogRecordV3(
        canonicalId="imdb:tt9400001",
        mediaKey="moviebox:p7_b_mk",
        title="Target B",
        available=True,
    )
    rec_c = CatalogRecordV3(
        canonicalId="imdb:tt9400002",
        mediaKey="moviebox:p7_c_mk",
        title="Retargeted C",
        available=True,
    )
    sid_b = _shard_id_for_media_key(rec_b.canonicalId)
    seed._catalog_col(db).document(sid_b).set({
        "shardId": sid_b,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [alias_key],
        "records": {alias_key: rec_b.model_dump(mode="json")},
    })
    # Redirect doc maps raw inline key A -> rec_b.canonicalId (B).
    seed._catalog_redirect_doc(db, alias_key).set({
        "fromCanonicalId": alias_key,
        "redirectTo": rec_b.canonicalId,
        "canonicalId": rec_b.canonicalId,
    })

    hydrator = EiV3Repository(prefix=prefix, db_override=db)
    first = hydrator.get_catalog_records_by_ids([alias_key])
    assert first[alias_key].canonicalId == rec_b.canonicalId
    assert first[alias_key].title == "Target B"
    assert alias_key not in hydrator._point_record_cache
    assert rec_b.canonicalId in hydrator._point_record_cache

    # Retarget A -> C (per-record doc) and confirm requesting A serves C, not stale cached B.
    sid_c = _shard_id_for_media_key(rec_c.canonicalId)
    seed._catalog_record_doc(db, sid_c, rec_c.canonicalId).set(rec_c.model_dump(mode="json"))
    seed._catalog_redirect_doc(db, alias_key).set({
        "fromCanonicalId": alias_key,
        "redirectTo": rec_c.canonicalId,
        "canonicalId": rec_c.canonicalId,
    })
    second = hydrator.get_catalog_records_by_ids([alias_key])
    assert second[alias_key].canonicalId == rec_c.canonicalId
    assert second[alias_key].title == "Retargeted C"
    assert alias_key not in hydrator._point_record_cache


def test_pass7_sqlite_hydration_rejects_cycle_and_missing_redirect_despite_matching_per_record_doc():
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass7_cycle_missing_vs_pr"
    seed = EiV3Repository(prefix=prefix, db_override=db)

    inline_cycle = CatalogRecordV3(
        canonicalId="moviebox:p7_cyc_a",
        mediaKey="moviebox:p7_cyc_shared_mk",
        title="Inline Cycled A",
        available=True,
    )
    pr_matching_cycle_mk = CatalogRecordV3(
        canonicalId="imdb:tt9500001",
        mediaKey="moviebox:p7_cyc_shared_mk",
        title="Per-Record Sharing Cycle MediaKey",
        available=True,
    )
    inline_missing_redir = CatalogRecordV3(
        canonicalId="moviebox:p7_miss_c",
        mediaKey="moviebox:p7_miss_shared_mk",
        title="Inline Missing Redir C",
        available=True,
    )
    pr_matching_miss_mk = CatalogRecordV3(
        canonicalId="imdb:tt9500002",
        mediaKey="moviebox:p7_miss_shared_mk",
        title="Per-Record Sharing Missing MediaKey",
        available=True,
    )

    sid = _shard_id_for_media_key(inline_cycle.canonicalId)
    seed._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 2,
        "canonicalIds": [inline_cycle.canonicalId, inline_missing_redir.canonicalId],
        "records": {
            inline_cycle.canonicalId: inline_cycle.model_dump(mode="json"),
            inline_missing_redir.canonicalId: inline_missing_redir.model_dump(mode="json"),
        },
    })
    seed._catalog_record_doc(
        db, _shard_id_for_media_key(pr_matching_cycle_mk.canonicalId), pr_matching_cycle_mk.canonicalId
    ).set(pr_matching_cycle_mk.model_dump(mode="json"))
    seed._catalog_record_doc(
        db, _shard_id_for_media_key(pr_matching_miss_mk.canonicalId), pr_matching_miss_mk.canonicalId
    ).set(pr_matching_miss_mk.model_dump(mode="json"))

    # Redirect cycle A -> B -> A
    seed._catalog_redirect_doc(db, inline_cycle.canonicalId).set({
        "fromCanonicalId": inline_cycle.canonicalId,
        "redirectTo": "moviebox:p7_cyc_b",
        "canonicalId": "moviebox:p7_cyc_b",
    })
    seed._catalog_redirect_doc(db, "moviebox:p7_cyc_b").set({
        "fromCanonicalId": "moviebox:p7_cyc_b",
        "redirectTo": inline_cycle.canonicalId,
        "canonicalId": inline_cycle.canonicalId,
    })
    # Redirect to missing target C -> imdb:tt9599999
    seed._catalog_redirect_doc(db, inline_missing_redir.canonicalId).set({
        "fromCanonicalId": inline_missing_redir.canonicalId,
        "redirectTo": "imdb:tt9599999",
        "canonicalId": "imdb:tt9599999",
    })

    hydrator = EiV3Repository(prefix=prefix, db_override=db)
    out = hydrator.get_catalog_records_by_ids([inline_cycle.canonicalId, inline_missing_redir.canonicalId])

    assert inline_cycle.canonicalId not in out
    assert inline_cycle.canonicalId not in hydrator._point_record_cache
    assert inline_missing_redir.canonicalId not in out
    assert inline_missing_redir.canonicalId not in hydrator._point_record_cache


def test_pass8_sqlite_hydration_prefers_redirect_over_stale_per_record_doc():
    """Finding 1: per-record doc A alongside redirect A -> B returns B (not A) and never caches A; A -> missing omits A."""
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass8_redir_over_pr"
    seed = EiV3Repository(prefix=prefix, db_override=db)

    rec_a = CatalogRecordV3(
        canonicalId="moviebox:p8_stale_a",
        mediaKey="moviebox:p8_stale_a",
        title="Stale Per-Record A",
        available=True,
    )
    rec_b = CatalogRecordV3(
        canonicalId="imdb:tt9600001",
        mediaKey="moviebox:p8_b_mk",
        title="Canonical Per-Record B",
        available=True,
    )
    rec_c = CatalogRecordV3(
        canonicalId="moviebox:p8_stale_c",
        mediaKey="moviebox:p8_stale_c",
        title="Stale Per-Record C With Missing Target",
        available=True,
    )

    seed._catalog_record_doc(db, _shard_id_for_media_key(rec_a.canonicalId), rec_a.canonicalId).set(
        rec_a.model_dump(mode="json")
    )
    seed._catalog_record_doc(db, _shard_id_for_media_key(rec_b.canonicalId), rec_b.canonicalId).set(
        rec_b.model_dump(mode="json")
    )
    seed._catalog_record_doc(db, _shard_id_for_media_key(rec_c.canonicalId), rec_c.canonicalId).set(
        rec_c.model_dump(mode="json")
    )

    # Redirect A -> B (both per-record docs exist).
    seed._catalog_redirect_doc(db, rec_a.canonicalId).set({
        "fromCanonicalId": rec_a.canonicalId,
        "redirectTo": rec_b.canonicalId,
        "canonicalId": rec_b.canonicalId,
    })
    # Redirect C -> missing (per-record doc C exists).
    seed._catalog_redirect_doc(db, rec_c.canonicalId).set({
        "fromCanonicalId": rec_c.canonicalId,
        "redirectTo": "imdb:tt9699999",
        "canonicalId": "imdb:tt9699999",
    })

    hydrator = EiV3Repository(prefix=prefix, db_override=db)
    out = hydrator.get_catalog_records_by_ids([rec_a.canonicalId, rec_c.canonicalId])

    assert out[rec_a.canonicalId].canonicalId == rec_b.canonicalId
    assert out[rec_a.canonicalId].title == "Canonical Per-Record B"
    assert rec_a.canonicalId not in hydrator._point_record_cache
    assert rec_b.canonicalId in hydrator._point_record_cache

    assert rec_c.canonicalId not in out
    assert rec_c.canonicalId not in hydrator._point_record_cache


def test_pass8_migrate_legacy_catalog_shards_skips_redirected_inline_aliases():
    """Finding 1: migrate_legacy_catalog_shards must not write per-record docs for already-redirected inline aliases."""
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass8_migrate_redir_skip"
    repo = EiV3Repository(prefix=prefix, db_override=db)

    rec_redirected = CatalogRecordV3(
        canonicalId="moviebox:p8_mig_old",
        mediaKey="moviebox:p8_mig_old",
        title="Redirected Alias Old",
        available=True,
    )
    rec_key_redirected = CatalogRecordV3(
        canonicalId="imdb:tt9600100",
        mediaKey="moviebox:p8_mig_b_mk",
        title="Entry Under Redirected Key",
        available=True,
    )
    rec_keep = CatalogRecordV3(
        canonicalId="imdb:tt9600101",
        mediaKey="moviebox:p8_mig_keep",
        title="Active Non-Redirected Record",
        available=True,
    )

    sid = _shard_id_for_media_key(rec_redirected.canonicalId)
    # Place all three in one shard doc so a single shard migration tests all cases.
    repo._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 3,
        "canonicalIds": [rec_redirected.canonicalId, "moviebox:p8_mig_old_key2", rec_keep.canonicalId],
        "records": {
            rec_redirected.canonicalId: rec_redirected.model_dump(mode="json"),
            "moviebox:p8_mig_old_key2": rec_key_redirected.model_dump(mode="json"),
            rec_keep.canonicalId: rec_keep.model_dump(mode="json"),
        },
    })
    repo._catalog_redirect_doc(db, rec_redirected.canonicalId).set({
        "fromCanonicalId": rec_redirected.canonicalId,
        "redirectTo": "imdb:tt9600199",
        "canonicalId": "imdb:tt9600199",
    })
    repo._catalog_redirect_doc(db, "moviebox:p8_mig_old_key2").set({
        "fromCanonicalId": "moviebox:p8_mig_old_key2",
        "redirectTo": rec_key_redirected.canonicalId,
        "canonicalId": rec_key_redirected.canonicalId,
    })

    res = repo.migrate_legacy_catalog_shards()
    assert res["migratedShards"] == 1
    assert res["migratedRecords"] == 2

    assert repo._catalog_record_doc(db, sid, rec_redirected.canonicalId).get().exists is False
    assert repo._catalog_record_doc(db, sid, "moviebox:p8_mig_old_key2").get().exists is False
    rescued_doc = repo._catalog_record_doc(
        db, _shard_id_for_media_key(rec_key_redirected.canonicalId), rec_key_redirected.canonicalId
    ).get()
    assert rescued_doc.exists is True
    assert rescued_doc.to_dict()["title"] == "Entry Under Redirected Key"
    kept_doc = repo._catalog_record_doc(db, sid, rec_keep.canonicalId).get()
    assert kept_doc.exists is True
    assert kept_doc.to_dict()["title"] == "Active Non-Redirected Record"


def test_pass8_sqlite_hydration_rejects_redirect_chain_exceeding_16_hops():
    """Finding 2: 17-hop chain A0 -> ... -> A17 rejects A0 cleanly instead of returning/caching A16."""
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass8_hop_cap_17"
    seed = EiV3Repository(prefix=prefix, db_override=db)

    nodes = [f"moviebox:p8_hop_{i}" for i in range(18)]  # A0 .. A17 (17 hops)
    for i in range(17):
        seed._catalog_redirect_doc(db, nodes[i]).set({
            "fromCanonicalId": nodes[i],
            "redirectTo": nodes[i + 1],
            "canonicalId": nodes[i + 1],
        })

    rec_16 = CatalogRecordV3(
        canonicalId=nodes[16],
        mediaKey=nodes[16],
        title="Intermediate Record A16",
        available=True,
    )
    rec_17 = CatalogRecordV3(
        canonicalId=nodes[17],
        mediaKey=nodes[17],
        title="Terminal Record A17",
        available=True,
    )
    seed._catalog_record_doc(db, _shard_id_for_media_key(rec_16.canonicalId), rec_16.canonicalId).set(
        rec_16.model_dump(mode="json")
    )
    seed._catalog_record_doc(db, _shard_id_for_media_key(rec_17.canonicalId), rec_17.canonicalId).set(
        rec_17.model_dump(mode="json")
    )

    hydrator = EiV3Repository(prefix=prefix, db_override=db)
    out = hydrator.get_catalog_records_by_ids([nodes[0]])

    assert nodes[0] not in out
    assert nodes[0] not in hydrator._point_record_cache
    assert nodes[16] not in hydrator._point_record_cache
    assert nodes[17] not in hydrator._point_record_cache

    # Exactly 16 hops (A1 -> ... -> A17, where A17 has no redirect doc) resolves cleanly to A17.
    out_16 = hydrator.get_catalog_records_by_ids([nodes[1]])
    assert out_16[nodes[1]].canonicalId == nodes[17]
    assert out_16[nodes[1]].title == "Terminal Record A17"
    assert nodes[1] not in hydrator._point_record_cache
    assert nodes[17] in hydrator._point_record_cache


def test_pass9_migrate_rescues_alias_keyed_record_targeting_own_canonical_id():
    """Pass 9 Finding 1: Inline entry keyed by alias with canonicalId==target and alias->target survives migration."""
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass9_mig_rescue"
    repo = EiV3Repository(prefix=prefix, db_override=db)

    # Place record keyed by alias where alias -> target and rec.canonicalId == target.
    alias_key = "moviebox:p9_alias_only"
    target_cid = "imdb:tt9700100"
    rec = CatalogRecordV3(
        canonicalId=target_cid,
        mediaKey="moviebox:p9_target_mk",
        title="Only Copy Under Alias Key",
        available=True,
    )
    sid = _shard_id_for_media_key(target_cid)
    repo._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [alias_key],
        "records": {
            alias_key: rec.model_dump(mode="json"),
        },
    })
    repo._catalog_redirect_doc(db, alias_key).set({
        "fromCanonicalId": alias_key,
        "redirectTo": target_cid,
        "canonicalId": target_cid,
    })

    res = repo.migrate_legacy_catalog_shards()
    assert res["migratedShards"] == 1
    assert res["migratedRecords"] == 1

    # Alias doc must not be created, while canonical target doc survives and manifest matches.
    assert repo._catalog_record_doc(db, sid, alias_key).get().exists is False
    target_doc = repo._catalog_record_doc(db, sid, target_cid).get()
    assert target_doc.exists is True
    assert target_doc.to_dict()["title"] == "Only Copy Under Alias Key"

    manifest = repo._catalog_col(db).document(sid).get().to_dict()
    assert manifest["records"] == {}
    assert manifest["migratedToPerRecordDocs"] is True
    assert manifest["recordCount"] == 1
    assert manifest["canonicalIds"] == [target_cid]
    assert manifest["lookupIndex"].get("moviebox:p9_target_mk") == target_cid

    # Remains readable afterward via both target and alias IDs.
    reader = EiV3Repository(prefix=prefix, db_override=db)
    got = reader.get_catalog_records_by_ids([target_cid, alias_key])
    assert got[target_cid].canonicalId == target_cid
    assert got[alias_key].canonicalId == target_cid
    assert got[target_cid].title == "Only Copy Under Alias Key"
    assert alias_key not in reader._point_record_cache
    assert target_cid in reader._point_record_cache


def test_pass9_migrate_skips_model_entry_redirected_by_canonical_id_or_media_key():
    """Pass 9 Finding 3: Migration skips CatalogRecordV3 entries when canonicalId or mediaKey redirects elsewhere."""
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass9_mig_model_redir"
    repo = EiV3Repository(prefix=prefix, db_override=db)

    rec_cid_redir = CatalogRecordV3(
        canonicalId="moviebox:p9_old_cid",
        mediaKey="moviebox:p9_old_cid_mk",
        title="Redirected By CanonicalId",
        available=True,
    )
    rec_mk_redir = CatalogRecordV3(
        canonicalId="moviebox:p9_old_mk_cid",
        mediaKey="moviebox:p9_old_mk",
        title="Redirected By MediaKey",
        available=True,
    )
    rec_keep = CatalogRecordV3(
        canonicalId="imdb:tt9700201",
        mediaKey="moviebox:p9_keep_mk",
        title="Live Canonical Record",
        available=True,
    )

    sid = _shard_id_for_media_key(rec_keep.canonicalId)
    repo._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 3,
        "canonicalIds": ["different-key-cid", "different-key-mk", rec_keep.canonicalId],
        "records": {
            "different-key-cid": rec_cid_redir.model_dump(mode="json"),
            "different-key-mk": rec_mk_redir.model_dump(mode="json"),
            rec_keep.canonicalId: rec_keep.model_dump(mode="json"),
        },
    })
    repo._catalog_redirect_doc(db, rec_cid_redir.canonicalId).set({
        "fromCanonicalId": rec_cid_redir.canonicalId,
        "redirectTo": "imdb:tt9700299",
        "canonicalId": "imdb:tt9700299",
    })
    repo._catalog_redirect_doc(db, rec_mk_redir.mediaKey).set({
        "fromCanonicalId": rec_mk_redir.mediaKey,
        "redirectTo": "imdb:tt9700298",
        "canonicalId": "imdb:tt9700298",
    })

    res = repo.migrate_legacy_catalog_shards()
    assert res["migratedShards"] == 1
    assert res["migratedRecords"] == 1

    assert repo._catalog_record_doc(db, sid, "different-key-cid").get().exists is False
    assert repo._catalog_record_doc(db, sid, "different-key-mk").get().exists is False
    assert repo._catalog_record_doc(db, sid, rec_cid_redir.canonicalId).get().exists is False
    assert repo._catalog_record_doc(db, sid, rec_mk_redir.canonicalId).get().exists is False
    assert repo._catalog_record_doc(db, sid, rec_keep.canonicalId).get().exists is True

    manifest = repo._catalog_col(db).document(sid).get().to_dict()
    assert manifest["recordCount"] == 1
    assert manifest["canonicalIds"] == [rec_keep.canonicalId]
    assert "different-key-cid" not in manifest["lookupIndex"].values()
    assert "different-key-mk" not in manifest["lookupIndex"].values()


def test_pass9_sqlite_hydration_validates_replacement_per_record_doc_chain():
    """Pass 9 Finding 2: doc x(cid=a), a->b, doc b(cid=c), c->missing rejects x without caching x or c."""
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass9_hydration_chain"
    seed = EiV3Repository(prefix=prefix, db_override=db)

    rec_x = CatalogRecordV3(
        canonicalId="moviebox:p9_h_a",
        mediaKey="moviebox:p9_h_a",
        title="Stale Doc X With Canonical A",
        available=True,
    )
    rec_b = CatalogRecordV3(
        canonicalId="moviebox:p9_h_c",
        mediaKey="moviebox:p9_h_c",
        title="Stale Doc B With Canonical C",
        available=True,
    )
    seed._catalog_record_doc(db, _shard_id_for_media_key("moviebox:p9_h_x"), "moviebox:p9_h_x").set(
        rec_x.model_dump(mode="json")
    )
    seed._catalog_record_doc(db, _shard_id_for_media_key("moviebox:p9_h_b"), "moviebox:p9_h_b").set(
        rec_b.model_dump(mode="json")
    )
    seed._catalog_redirect_doc(db, "moviebox:p9_h_a").set({
        "fromCanonicalId": "moviebox:p9_h_a",
        "redirectTo": "moviebox:p9_h_b",
        "canonicalId": "moviebox:p9_h_b",
    })
    seed._catalog_redirect_doc(db, "moviebox:p9_h_c").set({
        "fromCanonicalId": "moviebox:p9_h_c",
        "redirectTo": "moviebox:p9_h_missing",
        "canonicalId": "moviebox:p9_h_missing",
    })

    hydrator = EiV3Repository(prefix=prefix, db_override=db)
    out = hydrator.get_catalog_records_by_ids(["moviebox:p9_h_x"])
    assert "moviebox:p9_h_x" not in out
    assert "moviebox:p9_h_c" not in out
    assert "moviebox:p9_h_x" not in hydrator._point_record_cache
    assert "moviebox:p9_h_a" not in hydrator._point_record_cache
    assert "moviebox:p9_h_b" not in hydrator._point_record_cache
    assert "moviebox:p9_h_c" not in hydrator._point_record_cache

    # Once missing terminal doc exists with non-redirecting canonicalId, returns it and caches ONLY terminal ID.
    rec_d = CatalogRecordV3(
        canonicalId="moviebox:p9_h_missing",
        mediaKey="moviebox:p9_h_missing",
        title="Terminal Canonical D",
        available=True,
    )
    seed._catalog_record_doc(db, _shard_id_for_media_key(rec_d.canonicalId), rec_d.canonicalId).set(
        rec_d.model_dump(mode="json")
    )
    out_ok = hydrator.get_catalog_records_by_ids(["moviebox:p9_h_x"])
    assert out_ok["moviebox:p9_h_x"].canonicalId == "moviebox:p9_h_missing"
    assert out_ok["moviebox:p9_h_x"].title == "Terminal Canonical D"
    assert "moviebox:p9_h_x" not in hydrator._point_record_cache
    assert "moviebox:p9_h_a" not in hydrator._point_record_cache
    assert "moviebox:p9_h_b" not in hydrator._point_record_cache
    assert "moviebox:p9_h_c" not in hydrator._point_record_cache
    assert "moviebox:p9_h_missing" in hydrator._point_record_cache


def test_pass9_tx_upsert_and_stream_outcome_abort_on_17_hop_redirect_chain():
    """Pass 9 Finding 4: 17-hop chain A0->...->A17 aborts upsert and playback outcome without writing A16."""
    from ei.v3_models import CatalogShardV3, ProviderPresenceV3
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass9_tx_hop17"
    writer = EiV3Repository(prefix=prefix, db_override=db)
    stale = EiV3Repository(prefix=prefix, db_override=db)

    nodes = [f"moviebox:p9_tx_{i}" for i in range(18)]  # A0 .. A17 (17 hops)
    for i in range(17):
        writer._catalog_redirect_doc(db, nodes[i]).set({
            "fromCanonicalId": nodes[i],
            "redirectTo": nodes[i + 1],
            "canonicalId": nodes[i + 1],
        })

    # Seed A16 and A17 docs so we can assert neither is modified/overwritten on unresolved A0.
    rec_16 = CatalogRecordV3(
        canonicalId=nodes[16],
        mediaKey=nodes[16],
        providerId="moviebox",
        titleId="p9_tx_16",
        title="Intermediate A16",
        providers={"moviebox": ProviderPresenceV3(providerId="moviebox", providerItemId="p9_tx_16", mediaKey=nodes[16], streamStatus="UNKNOWN")},
    )
    rec_17 = CatalogRecordV3(
        canonicalId=nodes[17],
        mediaKey=nodes[17],
        providerId="moviebox",
        titleId="p9_tx_17",
        title="Terminal A17",
        providers={"moviebox": ProviderPresenceV3(providerId="moviebox", providerItemId="p9_tx_17", mediaKey=nodes[17], streamStatus="UNKNOWN")},
    )
    writer._catalog_record_doc(db, _shard_id_for_media_key(nodes[16]), nodes[16]).set(rec_16.model_dump(mode="json"))
    writer._catalog_record_doc(db, _shard_id_for_media_key(nodes[17]), nodes[17]).set(rec_17.model_dump(mode="json"))

    # Seed stale worker cache with A0 so resolve_catalog_record hits A0 for playback outcome.
    stale_a0 = CatalogRecordV3(
        canonicalId=nodes[0],
        mediaKey=nodes[0],
        providerId="moviebox",
        titleId="p9_tx_0",
        title="Stale A0",
        synopsis="Should Not Land On A16",
        providers={"moviebox": ProviderPresenceV3(providerId="moviebox", providerItemId="p9_tx_0", mediaKey=nodes[0], streamStatus="UNKNOWN")},
    )
    with stale._lock:
        sid0 = _shard_id_for_media_key(nodes[0])
        stale._catalog_shards[sid0] = CatalogShardV3(shardId=sid0, records={nodes[0]: stale_a0})
        stale._rebuild_catalog_indexes_locked()
        stale._catalog_cache_exp = float("inf")

    # 1) Transactional upsert on A0 must abort/skip cleanly.
    upserted = writer.upsert_catalog_records([stale_a0])
    assert upserted == 0
    assert writer._catalog_record_doc(db, _shard_id_for_media_key(nodes[0]), nodes[0]).get().exists is False
    a16_after_upsert = writer._catalog_record_doc(db, _shard_id_for_media_key(nodes[16]), nodes[16]).get().to_dict()
    assert a16_after_upsert["synopsis"] != "Should Not Land On A16"
    assert a16_after_upsert["title"] == "Intermediate A16"
    assert writer._catalog_redirect_doc(db, nodes[0]).get().to_dict()["redirectTo"] == nodes[1]

    # 2) Transactional playback outcome on A0 must abort/skip cleanly without mutating A16 or evicting A0.
    out = stale.record_provider_stream_outcome("moviebox", "p9_tx_0", playable=True)
    assert out is None
    a16_after_outcome = writer._catalog_record_doc(db, _shard_id_for_media_key(nodes[16]), nodes[16]).get().to_dict()
    assert a16_after_outcome["providers"]["moviebox"]["streamStatus"] == "UNKNOWN"
    assert "moviebox" not in a16_after_outcome["providers"] or a16_after_outcome["providers"]["moviebox"].get("lastPlaybackSuccessAtMs", 0) == 0
    assert writer._catalog_redirect_doc(db, nodes[0]).get().to_dict()["redirectTo"] == nodes[1]

    # 3) _follow_catalog_redirect_in_tx directly reports resolved_ok=False for 17 hops and True for 16 hops.
    with db.transaction() as tx:
        tgt_17, _reads_17, ok_17 = writer._follow_catalog_redirect_in_tx(db, tx, nodes[0])
        tgt_16, _reads_16, ok_16 = writer._follow_catalog_redirect_in_tx(db, tx, nodes[1])
    assert ok_17 is False
    assert tgt_17 == nodes[16]
    assert ok_16 is True
    assert tgt_16 == nodes[17]


def test_pass10_migrate_preserves_existing_newer_per_record_doc_and_rebuilds_manifest_from_durable():
    """Pass 10 Finding 1: Migration uses transactional create-if-absent and never overwrites newer per-record docs."""
    from ei.v3_models import ProviderPresenceV3
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass10_mig_preserve"
    repo = EiV3Repository(prefix=prefix, db_override=db)

    cid = "imdb:tt9800101"
    sid = _shard_id_for_media_key(cid)
    older_inline = CatalogRecordV3(
        canonicalId=cid,
        mediaKey="moviebox:p10_old_mk",
        providerId="moviebox",
        titleId="p10_old_mk",
        title="Older Inline Copy",
        available=True,
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="p10_old_mk",
                mediaKey="moviebox:p10_old_mk",
                streamStatus="UNKNOWN",
            )
        },
    )
    newer_durable = CatalogRecordV3(
        canonicalId=cid,
        mediaKey="moviebox:p10_new_mk",
        providerId="moviebox",
        titleId="p10_new_mk",
        title="Newer Durable Copy",
        available=True,
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="p10_new_mk",
                mediaKey="moviebox:p10_new_mk",
                streamStatus="PLAYABLE",
            )
        },
    )
    fresh_cid = "imdb:tt9800102"
    for n in range(9800102, 9800400):
        cand = f"imdb:tt{n}"
        if _shard_id_for_media_key(cand) == sid:
            fresh_cid = cand
            break
    new_inline = CatalogRecordV3(
        canonicalId=fresh_cid,
        mediaKey="moviebox:p10_fresh_mk",
        title="Fresh Inline To Create",
        available=True,
    )

    repo._catalog_record_doc(db, sid, cid).set(newer_durable.model_dump(mode="json"))
    repo._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 2,
        "canonicalIds": [cid, fresh_cid],
        "records": {
            cid: older_inline.model_dump(mode="json"),
            fresh_cid: new_inline.model_dump(mode="json"),
        },
    })
    repo._catalog_col(db).document("serving_pool").set({
        "records": [older_inline.model_dump(mode="json")],
        "publishGeneration": 0,
    })

    res = repo.migrate_legacy_catalog_shards()
    assert res["migratedShards"] == 1
    assert res["migratedRecords"] == 1

    stored = repo._catalog_record_doc(db, sid, cid).get().to_dict()
    assert stored["title"] == "Newer Durable Copy"
    assert stored["mediaKey"] == "moviebox:p10_new_mk"
    assert stored["providers"]["moviebox"]["streamStatus"] == "PLAYABLE"
    assert repo._catalog_record_doc(db, sid, fresh_cid).get().exists is True

    manifest = repo._catalog_col(db).document(sid).get().to_dict()
    assert manifest["records"] == {}
    assert manifest["migratedToPerRecordDocs"] is True
    assert manifest["recordCount"] == 2
    assert set(manifest["canonicalIds"]) == {cid, fresh_cid}
    # lookupIndex must reflect the durable record, NOT the stale inline mediaKey.
    assert manifest["lookupIndex"].get("moviebox:p10_new_mk") == cid
    assert "moviebox:p10_old_mk" not in manifest["lookupIndex"]

    pool = repo._catalog_col(db).document("serving_pool").get().to_dict()
    pool_by_id = {r["canonicalId"]: r for r in pool["records"]}
    assert pool_by_id[cid]["title"] == "Newer Durable Copy"
    assert fresh_cid in pool_by_id


def test_pass10_migrate_cross_shard_rescue_updates_dest_manifest_lookup_and_serving_pool():
    """Pass 10 Finding 2: Cross-shard rescue updates destination manifest, provider-key lookup, and serving_pool."""
    from ei.v3_models import ProviderPresenceV3
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass10_mig_xshard"
    repo = EiV3Repository(prefix=prefix, db_override=db)

    src_alias = "moviebox:p10_xsrc_alias"
    src_sid = _shard_id_for_media_key(src_alias)
    dest_cid = "imdb:tt9800201"
    for n in range(9800201, 9800500):
        cand = f"imdb:tt{n}"
        if _shard_id_for_media_key(cand) != src_sid:
            dest_cid = cand
            break
    dest_sid = _shard_id_for_media_key(dest_cid)
    assert dest_sid != src_sid

    rescued_rec = CatalogRecordV3(
        canonicalId=dest_cid,
        mediaKey="moviebox:p10_xdest_mk",
        providerId="moviebox",
        titleId="p10_xdest_mk",
        title="Cross-Shard Rescued Title",
        available=True,
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="p10_xdest_mk",
                mediaKey="moviebox:p10_xdest_mk",
                streamStatus="PLAYABLE",
            )
        },
    )
    unmig_dest_cid = "imdb:tt9800901"
    for n in range(9800901, 9801200):
        cand = f"imdb:tt{n}"
        if _shard_id_for_media_key(cand) == dest_sid and cand != dest_cid:
            unmig_dest_cid = cand
            break
    unmig_dest_rec = CatalogRecordV3(
        canonicalId=unmig_dest_cid,
        mediaKey="moviebox:p10_dest_unmig",
        providerId="moviebox",
        titleId="p10_dest_unmig",
        title="Unmigrated Dest Inline Record",
        available=True,
    )

    repo._catalog_col(db).document(src_sid).set({
        "shardId": src_sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [src_alias],
        "records": {src_alias: rescued_rec.model_dump(mode="json")},
    })
    repo._catalog_col(db).document(dest_sid).set({
        "shardId": dest_sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [unmig_dest_cid],
        "records": {unmig_dest_cid: unmig_dest_rec.model_dump(mode="json")},
    })
    repo._catalog_redirect_doc(db, src_alias).set({
        "fromCanonicalId": src_alias,
        "redirectTo": dest_cid,
        "canonicalId": dest_cid,
    })
    repo._catalog_col(db).document("serving_pool").set({
        "records": [],
        "publishGeneration": 0,
    })

    # Migrate ONLY src_sid (max_shards=1) when src_sid sorts before dest_sid, or verify with full run.
    # Use full max_shards=1 if src_sid < dest_sid; otherwise seed dest_sid after src_sid test by calling with
    # src_sid strictly smaller than dest_sid.
    if src_sid > dest_sid:
        # Swap target selection so we specifically exercise dest_sid NOT being itself migrated.
        found_pair = False
        for a_n in range(9802000, 9802200):
            cand_a = f"moviebox:p10_xsrc_{a_n}"
            s_a = _shard_id_for_media_key(cand_a)
            if s_a < dest_sid:
                src_alias = cand_a
                src_sid = s_a
                found_pair = True
                break
        assert found_pair
        # Rebuild DB cleanly for src_sid < dest_sid ordering.
        db = SqliteFirestoreClient(":memory:")
        repo = EiV3Repository(prefix=prefix, db_override=db)
        repo._catalog_col(db).document(src_sid).set({
            "shardId": src_sid,
            "schemaVersion": 3,
            "version": 1,
            "migratedToPerRecordDocs": False,
            "recordCount": 1,
            "canonicalIds": [src_alias],
            "records": {src_alias: rescued_rec.model_dump(mode="json")},
        })
        repo._catalog_col(db).document(dest_sid).set({
            "shardId": dest_sid,
            "schemaVersion": 3,
            "version": 1,
            "migratedToPerRecordDocs": False,
            "recordCount": 1,
            "canonicalIds": [unmig_dest_cid],
            "records": {unmig_dest_cid: unmig_dest_rec.model_dump(mode="json")},
        })
        repo._catalog_redirect_doc(db, src_alias).set({
            "fromCanonicalId": src_alias,
            "redirectTo": dest_cid,
            "canonicalId": dest_cid,
        })
        repo._catalog_col(db).document("serving_pool").set({
            "records": [],
            "publishGeneration": 0,
        })

    assert src_sid < dest_sid
    res = repo.migrate_legacy_catalog_shards(max_shards=1)
    assert res["migratedShards"] == 1
    assert res["migratedRecords"] == 1

    assert repo._catalog_record_doc(db, dest_sid, dest_cid).get().exists is True
    dest_manifest = repo._catalog_col(db).document(dest_sid).get().to_dict()
    assert dest_cid in dest_manifest["canonicalIds"]
    assert dest_manifest["lookupIndex"].get("moviebox:p10_xdest_mk") == dest_cid
    # Unmigrated inline record on dest_sid must be preserved since dest_sid was not itself migrated.
    assert unmig_dest_cid in dest_manifest["records"]
    assert unmig_dest_cid in dest_manifest["canonicalIds"]
    assert dest_manifest["migratedToPerRecordDocs"] is False
    assert dest_manifest["recordCount"] == 2

    # Fresh reader discovers rescued record immediately via provider key and serving_pool.
    reader = EiV3Repository(prefix=prefix, db_override=db)
    resolved = reader.resolve_catalog_record("moviebox:p10_xdest_mk")
    assert resolved is not None
    assert resolved.canonicalId == dest_cid
    assert resolved.title == "Cross-Shard Rescued Title"
    pool_ids = {r.canonicalId for r in reader.get_catalog_serving_pool()}
    assert dest_cid in pool_ids


def test_pass10_migrate_multihop_rescue_and_retains_cycle_or_over_hop_limit():
    """Pass 10 Finding 3: Multi-hop alias->mid->target rescues cleanly; cycles and >16 hops retain inline entries."""
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass10_mig_multihop"
    repo = EiV3Repository(prefix=prefix, db_override=db)

    alias = "moviebox:p10_mh_alias"
    mid = "moviebox:p10_mh_mid"
    target = "imdb:tt9800301"
    rec_mh = CatalogRecordV3(
        canonicalId=target,
        mediaKey="moviebox:p10_mh_mk",
        title="Multi-Hop Rescued Title",
        available=True,
    )

    cyc_a = "moviebox:p10_cyc_a"
    cyc_b = "moviebox:p10_cyc_b"
    rec_cyc = CatalogRecordV3(
        canonicalId=cyc_a,
        mediaKey="moviebox:p10_cyc_mk",
        title="Cycled Inline Only Copy",
        available=True,
    )

    hop_nodes = [f"moviebox:p10_overhop_{i}" for i in range(18)]  # 17 hops: 0 -> ... -> 17
    rec_over = CatalogRecordV3(
        canonicalId=hop_nodes[0],
        mediaKey="moviebox:p10_overhop_mk",
        title="Over-Hop Inline Only Copy",
        available=True,
    )

    sid = _shard_id_for_media_key(target)
    repo._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 3,
        "canonicalIds": [alias, cyc_a, hop_nodes[0]],
        "records": {
            alias: rec_mh.model_dump(mode="json"),
            cyc_a: rec_cyc.model_dump(mode="json"),
            hop_nodes[0]: rec_over.model_dump(mode="json"),
        },
    })
    # Multi-hop rescue chain: alias -> mid -> target
    repo._catalog_redirect_doc(db, alias).set({"fromCanonicalId": alias, "redirectTo": mid, "canonicalId": mid})
    repo._catalog_redirect_doc(db, mid).set({"fromCanonicalId": mid, "redirectTo": target, "canonicalId": target})
    # Cycle: cyc_a -> cyc_b -> cyc_a
    repo._catalog_redirect_doc(db, cyc_a).set({"fromCanonicalId": cyc_a, "redirectTo": cyc_b, "canonicalId": cyc_b})
    repo._catalog_redirect_doc(db, cyc_b).set({"fromCanonicalId": cyc_b, "redirectTo": cyc_a, "canonicalId": cyc_a})
    # 17-hop chain (>16 hops)
    for i in range(17):
        repo._catalog_redirect_doc(db, hop_nodes[i]).set({
            "fromCanonicalId": hop_nodes[i],
            "redirectTo": hop_nodes[i + 1],
            "canonicalId": hop_nodes[i + 1],
        })

    res = repo.migrate_legacy_catalog_shards()
    assert res["migratedShards"] == 0  # Retained inline entries remain
    assert res["migratedRecords"] == 1

    # Multi-hop entry was rescued to canonical destination.
    assert repo._catalog_record_doc(db, sid, target).get().exists is True
    assert repo._catalog_record_doc(db, sid, target).get().to_dict()["title"] == "Multi-Hop Rescued Title"
    assert repo._catalog_record_doc(db, sid, alias).get().exists is False

    # Cycled and >16-hop entries are NOT written as per-record docs AND are RETAINED inline.
    assert repo._catalog_record_doc(db, sid, cyc_a).get().exists is False
    assert repo._catalog_record_doc(db, sid, hop_nodes[0]).get().exists is False

    manifest = repo._catalog_col(db).document(sid).get().to_dict()
    assert manifest["migratedToPerRecordDocs"] is False
    assert cyc_a in manifest["records"]
    assert hop_nodes[0] in manifest["records"]
    assert alias not in manifest["records"]


def test_pass10_sqlite_hydration_validates_per_record_media_key_redirects_and_conflicts():
    """Pass 10 Finding 4: Per-record docs with redirected/cycled/conflicting mediaKey are rejected and not cached."""
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass10_pr_mk_redir"
    seed = EiV3Repository(prefix=prefix, db_override=db)

    # Case A: doc cid=imdb:tt9800401 (no redirect), mk=moviebox:p10_mk_a -> imdb:tt9800499 (missing).
    rec_a = CatalogRecordV3(
        canonicalId="imdb:tt9800401",
        mediaKey="moviebox:p10_mk_a",
        title="Stale Doc With Redirected MediaKey",
        available=True,
    )
    seed._catalog_record_doc(db, _shard_id_for_media_key(rec_a.canonicalId), rec_a.canonicalId).set(
        rec_a.model_dump(mode="json")
    )
    seed._catalog_redirect_doc(db, rec_a.mediaKey).set({
        "fromCanonicalId": rec_a.mediaKey,
        "redirectTo": "imdb:tt9800499",
        "canonicalId": "imdb:tt9800499",
    })

    # Case B: conflicting targets: cid -> t1, mk -> t2.
    rec_b = CatalogRecordV3(
        canonicalId="imdb:tt9800402",
        mediaKey="moviebox:p10_mk_b",
        title="Conflicting Redirect Targets",
        available=True,
    )
    seed._catalog_record_doc(db, _shard_id_for_media_key(rec_b.canonicalId), rec_b.canonicalId).set(
        rec_b.model_dump(mode="json")
    )
    seed._catalog_redirect_doc(db, rec_b.canonicalId).set({
        "fromCanonicalId": rec_b.canonicalId,
        "redirectTo": "imdb:tt9800481",
        "canonicalId": "imdb:tt9800481",
    })
    seed._catalog_redirect_doc(db, rec_b.mediaKey).set({
        "fromCanonicalId": rec_b.mediaKey,
        "redirectTo": "imdb:tt9800482",
        "canonicalId": "imdb:tt9800482",
    })

    # Case C: valid upgrade: mk -> cid (cid itself not redirected) MUST still return & cache under cid.
    rec_c = CatalogRecordV3(
        canonicalId="imdb:tt9800403",
        mediaKey="moviebox:p10_mk_c",
        title="Valid Upgraded Record",
        available=True,
    )
    seed._catalog_record_doc(db, _shard_id_for_media_key(rec_c.canonicalId), rec_c.canonicalId).set(
        rec_c.model_dump(mode="json")
    )
    seed._catalog_redirect_doc(db, rec_c.mediaKey).set({
        "fromCanonicalId": rec_c.mediaKey,
        "redirectTo": rec_c.canonicalId,
        "canonicalId": rec_c.canonicalId,
    })

    hydrator = EiV3Repository(prefix=prefix, db_override=db)
    out = hydrator.get_catalog_records_by_ids([rec_a.canonicalId, rec_b.canonicalId, rec_c.canonicalId])

    assert rec_a.canonicalId not in out
    assert rec_a.canonicalId not in hydrator._point_record_cache
    assert rec_a.mediaKey not in hydrator._point_record_cache

    assert rec_b.canonicalId not in out
    assert rec_b.canonicalId not in hydrator._point_record_cache
    assert rec_b.mediaKey not in hydrator._point_record_cache

    assert out[rec_c.canonicalId].title == "Valid Upgraded Record"
    assert rec_c.canonicalId in hydrator._point_record_cache

    # Once redirect target for Case A exists, follows mk_tgt cleanly and caches ONLY target.
    rec_target = CatalogRecordV3(
        canonicalId="imdb:tt9800499",
        mediaKey="moviebox:p10_mk_target",
        title="Canonical Redirect Target",
        available=True,
    )
    seed._catalog_record_doc(db, _shard_id_for_media_key(rec_target.canonicalId), rec_target.canonicalId).set(
        rec_target.model_dump(mode="json")
    )
    out_resolved = hydrator.get_catalog_records_by_ids([rec_a.canonicalId])
    assert out_resolved[rec_a.canonicalId].canonicalId == rec_target.canonicalId
    assert rec_a.canonicalId not in hydrator._point_record_cache
    assert rec_target.canonicalId in hydrator._point_record_cache


def test_pass10_inline_fallback_verifies_shared_media_key_per_record_redirect():
    """Pass 10 Finding 5: Inline record x sharing mediaKey with redirected per-record doc y->z does not return/cache y."""
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    prefix = "pass10_inline_shared_mk"
    seed = EiV3Repository(prefix=prefix, db_override=db)

    shared_mk = "moviebox:p10_shared_mk"
    rec_x_inline = CatalogRecordV3(
        canonicalId="moviebox:p10_inline_x",
        mediaKey=shared_mk,
        title="Inline Record X",
        available=True,
    )
    rec_y_pr = CatalogRecordV3(
        canonicalId="imdb:tt9800501",
        mediaKey=shared_mk,
        title="Redirected Per-Record Doc Y",
        available=True,
    )
    sid_x = _shard_id_for_media_key(rec_x_inline.canonicalId)
    seed._catalog_col(db).document(sid_x).set({
        "shardId": sid_x,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [rec_x_inline.canonicalId],
        "records": {rec_x_inline.canonicalId: rec_x_inline.model_dump(mode="json")},
    })
    seed._catalog_record_doc(db, _shard_id_for_media_key(rec_y_pr.canonicalId), rec_y_pr.canonicalId).set(
        rec_y_pr.model_dump(mode="json")
    )
    seed._catalog_redirect_doc(db, rec_y_pr.canonicalId).set({
        "fromCanonicalId": rec_y_pr.canonicalId,
        "redirectTo": "imdb:tt9800599",
        "canonicalId": "imdb:tt9800599",
    })

    # When z (imdb:tt9800599) does not exist, neither y nor x is returned or cached.
    hydrator = EiV3Repository(prefix=prefix, db_override=db)
    out = hydrator.get_catalog_records_by_ids([rec_x_inline.canonicalId])
    assert rec_x_inline.canonicalId not in out
    assert rec_y_pr.canonicalId not in out
    assert rec_y_pr.canonicalId not in hydrator._point_record_cache
    assert rec_x_inline.canonicalId not in hydrator._point_record_cache
    assert shared_mk not in hydrator._point_record_cache

    # When z exists as a valid per-record doc, follows y->z and caches ONLY z (never y).
    rec_z = CatalogRecordV3(
        canonicalId="imdb:tt9800599",
        mediaKey="moviebox:p10_z_mk",
        title="Terminal Canonical Z",
        available=True,
    )
    seed._catalog_record_doc(db, _shard_id_for_media_key(rec_z.canonicalId), rec_z.canonicalId).set(
        rec_z.model_dump(mode="json")
    )
    out_z = hydrator.get_catalog_records_by_ids([rec_x_inline.canonicalId])
    assert out_z[rec_x_inline.canonicalId].canonicalId == rec_z.canonicalId
    assert rec_y_pr.canonicalId not in hydrator._point_record_cache
    assert rec_z.canonicalId in hydrator._point_record_cache


def test_pass11_migrate_aborts_on_concurrent_redirect_gen_bump_and_direct_redirect(monkeypatch):
    """Pass 11 Finding 1: Concurrent redirect (with or without redirectGeneration bump) never recreates old doc."""
    from ei.v3_repository import _shard_id_for_media_key

    # Subcase A: redirectGeneration bumped + redirect doc written + old doc deleted between redirect lookup and tx.
    db_a = SqliteFirestoreClient(":memory:")
    repo_a = EiV3Repository(prefix="pass11_redir_gen", db_override=db_a)
    old_cid = "imdb:tt9910001"
    new_cid = "imdb:tt9910002"
    sid_old = _shard_id_for_media_key(old_cid)
    sid_new = _shard_id_for_media_key(new_cid)
    rec_old = CatalogRecordV3(
        canonicalId=old_cid,
        mediaKey="moviebox:p11_old_mk",
        title="Old Redirected Title",
        available=True,
    )
    rec_new = CatalogRecordV3(
        canonicalId=new_cid,
        mediaKey="moviebox:p11_new_mk",
        title="Canonical Target Title",
        available=True,
    )
    repo_a._catalog_col(db_a).document(sid_old).set({
        "shardId": sid_old,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [old_cid],
        "records": {old_cid: rec_old.model_dump(mode="json")},
    })
    repo_a._catalog_record_doc(db_a, sid_new, new_cid).set(rec_new.model_dump(mode="json"))
    repo_a._catalog_col(db_a).document("serving_pool").set({
        "records": [rec_new.model_dump(mode="json")],
        "publishGeneration": 0,
    })

    orig_resolve_a = repo_a._resolve_catalog_redirect_chains
    injected_a = {"done": False}

    def resolve_then_redirect_with_bump(db, start_ids, *, max_hops=16):
        out = orig_resolve_a(db, start_ids, max_hops=max_hops)
        if not injected_a["done"]:
            injected_a["done"] = True
            repo_a._catalog_redirect_doc(db, old_cid).set({
                "fromCanonicalId": old_cid,
                "redirectTo": new_cid,
                "canonicalId": new_cid,
            })
            repo_a._catalog_redirect_meta_doc(db).set({"redirectGeneration": 1})
            repo_a._catalog_record_doc(db, sid_old, old_cid).delete()
        return out

    monkeypatch.setattr(repo_a, "_resolve_catalog_redirect_chains", resolve_then_redirect_with_bump)
    res_a = repo_a.migrate_legacy_catalog_shards()
    assert injected_a["done"] is True
    assert res_a["migratedShards"] == 1
    assert res_a["migratedRecords"] == 0
    assert repo_a._catalog_record_doc(db_a, sid_old, old_cid).get().exists is False
    manifest_a = repo_a._catalog_col(db_a).document(sid_old).get().to_dict()
    assert manifest_a["migratedToPerRecordDocs"] is True
    assert manifest_a["records"] == {}
    assert old_cid not in manifest_a["canonicalIds"]
    pool_a = repo_a._catalog_col(db_a).document("serving_pool").get().to_dict()
    assert old_cid not in {r["canonicalId"] for r in pool_a["records"]}

    # Subcase B: Direct redirect doc written WITHOUT bumping redirectGeneration (defense in depth).
    db_b = SqliteFirestoreClient(":memory:")
    repo_b = EiV3Repository(prefix="pass11_redir_direct", db_override=db_b)
    repo_b._catalog_col(db_b).document(sid_old).set({
        "shardId": sid_old,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [old_cid],
        "records": {old_cid: rec_old.model_dump(mode="json")},
    })
    repo_b._catalog_record_doc(db_b, sid_new, new_cid).set(rec_new.model_dump(mode="json"))

    orig_resolve_b = repo_b._resolve_catalog_redirect_chains
    injected_b = {"done": False}

    def resolve_then_direct_redirect_no_bump(db, start_ids, *, max_hops=16):
        out = orig_resolve_b(db, start_ids, max_hops=max_hops)
        if not injected_b["done"]:
            injected_b["done"] = True
            repo_b._catalog_redirect_doc(db, old_cid).set({
                "fromCanonicalId": old_cid,
                "redirectTo": new_cid,
                "canonicalId": new_cid,
            })
        return out

    monkeypatch.setattr(repo_b, "_resolve_catalog_redirect_chains", resolve_then_direct_redirect_no_bump)
    res_b = repo_b.migrate_legacy_catalog_shards()
    assert injected_b["done"] is True
    assert res_b["migratedShards"] == 1
    assert res_b["migratedRecords"] == 0
    assert repo_b._catalog_record_doc(db_b, sid_old, old_cid).get().exists is False
    manifest_b = repo_b._catalog_col(db_b).document(sid_old).get().to_dict()
    assert manifest_b["migratedToPerRecordDocs"] is True
    assert old_cid not in manifest_b["canonicalIds"]

    # Subcase C: Concurrent redirectGeneration bump mid-serving_pool rebuild retries and omits deleted old doc.
    db_c = SqliteFirestoreClient(":memory:")
    repo_c = EiV3Repository(prefix="pass11_pool_redir", db_override=db_c)
    keep_cid = "imdb:tt9910010"
    drop_cid = "imdb:tt9910011"
    sid_keep = _shard_id_for_media_key(keep_cid)
    sid_drop = _shard_id_for_media_key(drop_cid)
    rec_keep = CatalogRecordV3(canonicalId=keep_cid, mediaKey="moviebox:p11_keep_mk", title="Keep", available=True)
    rec_drop = CatalogRecordV3(canonicalId=drop_cid, mediaKey="moviebox:p11_drop_mk", title="Drop", available=True)
    repo_c._catalog_col(db_c).document(sid_keep).set({
        "shardId": sid_keep,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [keep_cid],
        "records": {keep_cid: rec_keep.model_dump(mode="json")},
    })
    repo_c._catalog_record_doc(db_c, sid_drop, drop_cid).set(rec_drop.model_dump(mode="json"))
    repo_c._catalog_col(db_c).document("serving_pool").set({"records": [], "publishGeneration": 0})

    orig_build_pool = repo_c._build_serving_pool_payload
    injected_c = {"done": False}

    def build_pool_then_bump(shards):
        res = orig_build_pool(shards)
        if not injected_c["done"]:
            injected_c["done"] = True
            repo_c._catalog_record_doc(db_c, sid_drop, drop_cid).delete()
            repo_c._catalog_redirect_doc(db_c, drop_cid).set({
                "fromCanonicalId": drop_cid,
                "redirectTo": keep_cid,
                "canonicalId": keep_cid,
            })
            repo_c._catalog_redirect_meta_doc(db_c).set({"redirectGeneration": 1})
        return res

    monkeypatch.setattr(repo_c, "_build_serving_pool_payload", build_pool_then_bump)
    repo_c.migrate_legacy_catalog_shards()
    assert injected_c["done"] is True
    pool_c = repo_c._catalog_col(db_c).document("serving_pool").get().to_dict()
    pool_ids_c = {r["canonicalId"] for r in pool_c["records"]}
    assert keep_cid in pool_ids_c
    assert drop_cid not in pool_ids_c


def test_pass11_migrate_preserves_concurrent_inline_updates_and_deletes(monkeypatch):
    """Pass 11 Finding 2: Concurrent updates to existing inline keys are retried or preserved, never discarded."""
    from ei.v3_repository import _shard_id_for_media_key

    # Subcase A: Migratable entry updated concurrently between snapshot and manifest write -> retried & newer persisted.
    db_a = SqliteFirestoreClient(":memory:")
    repo_a = EiV3Repository(prefix="pass11_inline_mig", db_override=db_a)
    cid = "imdb:tt9910101"
    sid = _shard_id_for_media_key(cid)
    rec_v1 = CatalogRecordV3(canonicalId=cid, mediaKey="moviebox:p11_in_mk", title="Title V1", available=True)
    rec_v2 = CatalogRecordV3(canonicalId=cid, mediaKey="moviebox:p11_in_mk", title="Title V2 Newer", available=True)
    repo_a._catalog_col(db_a).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [cid],
        "records": {cid: rec_v1.model_dump(mode="json")},
    })

    orig_run_tx_a = repo_a._run_db_tx
    injected_a = {"done": False}

    def run_tx_then_update_inline_once(db, fb_fs, fn):
        if not injected_a["done"] and getattr(fn, "__name__", "") == "_tx_update_manifest":
            injected_a["done"] = True
            sref = repo_a._catalog_col(db).document(sid)
            sdata = sref.get().to_dict()
            sdata["records"][cid] = rec_v2.model_dump(mode="json")
            sref.set(sdata, merge=False)
        return orig_run_tx_a(db, fb_fs, fn)

    monkeypatch.setattr(repo_a, "_run_db_tx", run_tx_then_update_inline_once)
    res_a = repo_a.migrate_legacy_catalog_shards()
    assert injected_a["done"] is True
    assert res_a["migratedShards"] == 1
    assert res_a["migratedRecords"] == 1
    stored_a = repo_a._catalog_record_doc(db_a, sid, cid).get().to_dict()
    assert stored_a["title"] == "Title V2 Newer"
    manifest_a = repo_a._catalog_col(db_a).document(sid).get().to_dict()
    assert manifest_a["migratedToPerRecordDocs"] is True
    assert manifest_a["records"] == {}

    # Subcase B: Unresolved retained entry updated concurrently -> newer retained value kept, deleted retained not resurrected.
    db_b = SqliteFirestoreClient(":memory:")
    repo_b = EiV3Repository(prefix="pass11_inline_ret", db_override=db_b)
    cyc_a = "moviebox:p11_cyc_a"
    cyc_b = "moviebox:p11_cyc_b"
    del_a = "moviebox:p11_del_a"
    del_b = "moviebox:p11_del_b"
    norm_cid = "imdb:tt9910102"
    sid_b = _shard_id_for_media_key(norm_cid)
    rec_cyc_v1 = CatalogRecordV3(canonicalId=cyc_a, mediaKey="moviebox:p11_cycmk", title="Cycle V1", available=True)
    rec_cyc_v2 = CatalogRecordV3(canonicalId=cyc_a, mediaKey="moviebox:p11_cycmk", title="Cycle V2 Newer", available=True)
    rec_del = CatalogRecordV3(canonicalId=del_a, mediaKey="moviebox:p11_delmk", title="Deleted Cycle", available=True)
    rec_norm = CatalogRecordV3(canonicalId=norm_cid, mediaKey="moviebox:p11_normmk", title="Normal", available=True)
    repo_b._catalog_col(db_b).document(sid_b).set({
        "shardId": sid_b,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 3,
        "canonicalIds": [cyc_a, del_a, norm_cid],
        "records": {
            cyc_a: rec_cyc_v1.model_dump(mode="json"),
            del_a: rec_del.model_dump(mode="json"),
            norm_cid: rec_norm.model_dump(mode="json"),
        },
    })
    repo_b._catalog_redirect_doc(db_b, cyc_a).set({"fromCanonicalId": cyc_a, "redirectTo": cyc_b, "canonicalId": cyc_b})
    repo_b._catalog_redirect_doc(db_b, cyc_b).set({"fromCanonicalId": cyc_b, "redirectTo": cyc_a, "canonicalId": cyc_a})
    repo_b._catalog_redirect_doc(db_b, del_a).set({"fromCanonicalId": del_a, "redirectTo": del_b, "canonicalId": del_b})
    repo_b._catalog_redirect_doc(db_b, del_b).set({"fromCanonicalId": del_b, "redirectTo": del_a, "canonicalId": del_a})

    orig_run_tx_b = repo_b._run_db_tx
    injected_b = {"done": False}

    def run_tx_then_mutate_retained(db, fb_fs, fn):
        if not injected_b["done"] and getattr(fn, "__name__", "") == "_tx_update_manifest":
            injected_b["done"] = True
            sref = repo_b._catalog_col(db).document(sid_b)
            sdata = sref.get().to_dict()
            sdata["records"][cyc_a] = rec_cyc_v2.model_dump(mode="json")
            sdata["records"].pop(del_a, None)
            sref.set(sdata, merge=False)
        return orig_run_tx_b(db, fb_fs, fn)

    monkeypatch.setattr(repo_b, "_run_db_tx", run_tx_then_mutate_retained)
    res_b = repo_b.migrate_legacy_catalog_shards()
    assert injected_b["done"] is True
    assert res_b["migratedShards"] == 0
    manifest_b = repo_b._catalog_col(db_b).document(sid_b).get().to_dict()
    assert manifest_b["migratedToPerRecordDocs"] is False
    assert manifest_b["records"][cyc_a]["title"] == "Cycle V2 Newer"
    assert del_a not in manifest_b["records"]
    assert norm_cid not in manifest_b["records"]

    # Subcase C: Concurrent updates persist on every attempt (exhaustion) -> preserve live entry verbatim, flag False.
    db_c = SqliteFirestoreClient(":memory:")
    repo_c = EiV3Repository(prefix="pass11_inline_exhaust", db_override=db_c)
    cid_c = "imdb:tt9910103"
    sid_c = _shard_id_for_media_key(cid_c)
    rec_c0 = CatalogRecordV3(canonicalId=cid_c, mediaKey="moviebox:p11_cmk", title="Title 0", available=True)
    repo_c._catalog_col(db_c).document(sid_c).set({
        "shardId": sid_c,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [cid_c],
        "records": {cid_c: rec_c0.model_dump(mode="json")},
    })

    orig_run_tx_c = repo_c._run_db_tx
    counter_c = {"n": 0}

    def run_tx_always_mutates(db, fb_fs, fn):
        if getattr(fn, "__name__", "") == "_tx_update_manifest":
            counter_c["n"] += 1
            sref = repo_c._catalog_col(db).document(sid_c)
            sdata = sref.get().to_dict()
            rec_next = rec_c0.model_copy(update={"title": f"Title Live {counter_c['n']}"})
            sdata["records"][cid_c] = rec_next.model_dump(mode="json")
            sref.set(sdata, merge=False)
        return orig_run_tx_c(db, fb_fs, fn)

    monkeypatch.setattr(repo_c, "_run_db_tx", run_tx_always_mutates)
    res_c = repo_c.migrate_legacy_catalog_shards()
    assert counter_c["n"] == 5
    assert res_c["migratedShards"] == 0
    assert res_c["migratedRecords"] == 0
    manifest_c = repo_c._catalog_col(db_c).document(sid_c).get().to_dict()
    assert manifest_c["migratedToPerRecordDocs"] is False
    assert manifest_c["records"][cid_c]["title"] == "Title Live 5"
    assert repo_c._catalog_record_doc(db_c, sid_c, cid_c).get().exists is False


def test_pass11_migrate_skips_unresolved_shards_without_starving_later_shards():
    """Pass 11 Finding 3: Unresolved shards do not consume max_shards slots or starve later shards."""
    from ei.v3_repository import _shard_id_for_media_key
    from ei.v3_routes import post_admin_catalog_migrate_v3
    import ei.v3_routes as v3_routes

    def _pick_cid_for_shard(target_sid: str, start: int) -> str:
        for n in range(start, start + 1000):
            cand = f"imdb:tt{n}"
            if _shard_id_for_media_key(cand) == target_sid:
                return cand
        raise AssertionError(f"Could not find cid for {target_sid}")

    def _seed_shards():
        db = SqliteFirestoreClient(":memory:")
        repo = EiV3Repository(prefix="pass11_no_starve", db_override=db)
        cyc_a = "moviebox:p11_s0_cyc_a"
        cyc_b = "moviebox:p11_s0_cyc_b"
        cid_1 = _pick_cid_for_shard("shard_01", 9921000)
        cid_2 = _pick_cid_for_shard("shard_02", 9922000)
        repo._catalog_col(db).document("shard_00").set({
            "shardId": "shard_00",
            "schemaVersion": 3,
            "version": 1,
            "migratedToPerRecordDocs": False,
            "recordCount": 1,
            "canonicalIds": [cyc_a],
            "records": {
                cyc_a: CatalogRecordV3(canonicalId=cyc_a, mediaKey="moviebox:p11_s0_mk", title="Cycle Only", available=True).model_dump(mode="json"),
            },
        })
        repo._catalog_redirect_doc(db, cyc_a).set({"fromCanonicalId": cyc_a, "redirectTo": cyc_b, "canonicalId": cyc_b})
        repo._catalog_redirect_doc(db, cyc_b).set({"fromCanonicalId": cyc_b, "redirectTo": cyc_a, "canonicalId": cyc_a})
        repo._catalog_col(db).document("shard_01").set({
            "shardId": "shard_01",
            "schemaVersion": 3,
            "version": 1,
            "migratedToPerRecordDocs": False,
            "recordCount": 1,
            "canonicalIds": [cid_1],
            "records": {
                cid_1: CatalogRecordV3(canonicalId=cid_1, mediaKey="moviebox:p11_s1_mk", title="Shard 1 Title", available=True).model_dump(mode="json"),
            },
        })
        repo._catalog_col(db).document("shard_02").set({
            "shardId": "shard_02",
            "schemaVersion": 3,
            "version": 1,
            "migratedToPerRecordDocs": False,
            "recordCount": 1,
            "canonicalIds": [cid_2],
            "records": {
                cid_2: CatalogRecordV3(canonicalId=cid_2, mediaKey="moviebox:p11_s2_mk", title="Shard 2 Title", available=True).model_dump(mode="json"),
            },
        })
        return db, repo, cyc_a, cid_1, cid_2

    # Repeated calls WITHOUT cursor must advance past unresolved shard_00.
    db_nc, repo_nc, cyc_a, cid_1, cid_2 = _seed_shards()
    r1 = repo_nc.migrate_legacy_catalog_shards(max_shards=1)
    assert r1["migratedShards"] == 1
    assert r1["migratedRecords"] == 1
    assert r1["unresolvedShards"] == ["shard_00"]
    assert r1["nextCursor"] == "shard_01"
    assert r1["hasMore"] is True
    assert repo_nc._catalog_record_doc(db_nc, "shard_01", cid_1).get().exists is True
    assert repo_nc._catalog_record_doc(db_nc, "shard_02", cid_2).get().exists is False

    r2 = repo_nc.migrate_legacy_catalog_shards(max_shards=1)
    assert r2["migratedShards"] == 1
    assert r2["migratedRecords"] == 1
    assert r2["unresolvedShards"] == ["shard_00"]
    assert r2["nextCursor"] is None
    assert r2["hasMore"] is False
    assert repo_nc._catalog_record_doc(db_nc, "shard_02", cid_2).get().exists is True
    assert cyc_a in repo_nc._catalog_col(db_nc).document("shard_00").get().to_dict()["records"]

    # Repeated calls WITH start_after_shard cursor also advance cleanly.
    db_c, repo_c, _cyc_a, cid_1c, cid_2c = _seed_shards()
    c1 = repo_c.migrate_legacy_catalog_shards(max_shards=1)
    assert c1["unresolvedShards"] == ["shard_00"]
    assert c1["nextCursor"] == "shard_01"
    assert c1["hasMore"] is True
    c2 = repo_c.migrate_legacy_catalog_shards(max_shards=1, start_after_shard=c1["nextCursor"])
    assert c2["migratedShards"] == 1
    assert c2["migratedRecords"] == 1
    assert c2["unresolvedShards"] == []
    assert c2["nextCursor"] is None
    assert c2["hasMore"] is False
    assert repo_c._catalog_record_doc(db_c, "shard_01", cid_1c).get().exists is True
    assert repo_c._catalog_record_doc(db_c, "shard_02", cid_2c).get().exists is True

    # Route forwards startAfterShard query parameter.
    db_r, repo_r, _cyc_ar, cid_1r, cid_2r = _seed_shards()
    orig_get_repo = v3_routes.get_ei_v3_repository
    v3_routes.get_ei_v3_repository = lambda: repo_r
    try:
        rr = post_admin_catalog_migrate_v3(maxShards=1, startAfterShard="shard_01", _=None)
    finally:
        v3_routes.get_ei_v3_repository = orig_get_repo
    assert rr["migratedShards"] == 1
    assert repo_r._catalog_record_doc(db_r, "shard_01", cid_1r).get().exists is False
    assert repo_r._catalog_record_doc(db_r, "shard_02", cid_2r).get().exists is True


# ---------------------------------------------------------------------------
# Pass 12 Review Fixes (PR #16) Regression Tests
# ---------------------------------------------------------------------------


def test_pass12_retry_exhaustion_rollback_and_legacy_meta_ownership(monkeypatch):
    """Pass 12 Finding 1: Durable _legacyMigrationMeta ownership, upgrade-on-retry, and exhaustion rollback."""
    from ei.v3_repository import _shard_id_for_media_key

    # Subcase A: Persistent inline updates exhaust retries -> stale migration doc rolled back
    # so _load_durable_catalog_shards_from_db immediately returns live inline value, and a
    # subsequent migrate_legacy_catalog_shards call cleanly migrates it.
    db_a = SqliteFirestoreClient(":memory:")
    repo_a = EiV3Repository(prefix="pass12_exhaust", db_override=db_a)
    cid_a = "imdb:tt9920001"
    sid_a = _shard_id_for_media_key(cid_a)
    rec_a0 = CatalogRecordV3(canonicalId=cid_a, mediaKey="moviebox:p12_a_mk", title="Title 0", available=True)
    repo_a._catalog_col(db_a).document(sid_a).set({
        "shardId": sid_a,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [cid_a],
        "records": {cid_a: rec_a0.model_dump(mode="json")},
    })

    orig_run_tx_a = repo_a._run_db_tx
    cnt_a = {"n": 0}

    def _mutate_every_manifest_tx(db, fb_fs, fn):
        if getattr(fn, "__name__", "") == "_tx_update_manifest":
            cnt_a["n"] += 1
            sref = repo_a._catalog_col(db).document(sid_a)
            sdata = sref.get().to_dict()
            sdata["records"][cid_a] = rec_a0.model_copy(update={"title": f"Title Live {cnt_a['n']}"}).model_dump(mode="json")
            sref.set(sdata, merge=False)
        return orig_run_tx_a(db, fb_fs, fn)

    monkeypatch.setattr(repo_a, "_run_db_tx", _mutate_every_manifest_tx)
    res_a1 = repo_a.migrate_legacy_catalog_shards()
    assert cnt_a["n"] == 5
    assert res_a1["migratedShards"] == 0
    assert res_a1["migratedRecords"] == 0
    assert repo_a._catalog_record_doc(db_a, sid_a, cid_a).get().exists is False
    loaded_after_exhaust, _ = repo_a._load_durable_catalog_shards_from_db(db_a, [sid_a])
    assert loaded_after_exhaust[sid_a].records[cid_a].title == "Title Live 5"
    assert loaded_after_exhaust[sid_a].migratedToPerRecordDocs is False

    # Subsequent migration call cleanly migrates the latest preserved inline value.
    monkeypatch.setattr(repo_a, "_run_db_tx", orig_run_tx_a)
    res_a2 = repo_a.migrate_legacy_catalog_shards()
    assert res_a2["migratedShards"] == 1
    assert res_a2["migratedRecords"] == 1
    assert repo_a._catalog_record_doc(db_a, sid_a, cid_a).get().to_dict()["title"] == "Title Live 5"
    manifest_a2 = repo_a._catalog_col(db_a).document(sid_a).get().to_dict()
    assert manifest_a2["migratedToPerRecordDocs"] is True
    assert manifest_a2["records"] == {}

    # Subcase B: Crashed-call doc WITH matching _legacyMigrationMeta is upgraded in place.
    # Subcase C: Authoritative durable doc WITHOUT _legacyMigrationMeta (or mismatched meta) is NEVER overwritten.
    db_b = SqliteFirestoreClient(":memory:")
    repo_b = EiV3Repository(prefix="pass12_meta_own", db_override=db_b)
    def _pick_cid_same_shard(target_sid: str, start: int) -> str:
        for n in range(start, start + 1000):
            cand = f"imdb:tt{n}"
            if _shard_id_for_media_key(cand) == target_sid:
                return cand
        raise AssertionError(f"Could not find cid for {target_sid}")

    cid_mig = _pick_cid_same_shard("shard_02", 9920100)
    cid_auth = _pick_cid_same_shard("shard_02", 9920200)
    cid_wrong_meta = _pick_cid_same_shard("shard_02", 9920300)
    sid_b = "shard_02"
    rec_mig_old = CatalogRecordV3(canonicalId=cid_mig, mediaKey="moviebox:p12_mig", title="Crashed Old", available=True)
    rec_mig_new = CatalogRecordV3(canonicalId=cid_mig, mediaKey="moviebox:p12_mig", title="Inline Newer", available=True)
    rec_auth_dur = CatalogRecordV3(canonicalId=cid_auth, mediaKey="moviebox:p12_auth", title="Authoritative Durable", available=True)
    rec_auth_in = CatalogRecordV3(canonicalId=cid_auth, mediaKey="moviebox:p12_auth", title="Stale Inline", available=True)
    rec_wm_dur = CatalogRecordV3(canonicalId=cid_wrong_meta, mediaKey="moviebox:p12_wm", title="Other Owner Durable", available=True)
    rec_wm_in = CatalogRecordV3(canonicalId=cid_wrong_meta, mediaKey="moviebox:p12_wm", title="Inline Attempt", available=True)

    mig_old_payload = rec_mig_old.model_dump(mode="json")
    mig_old_payload["_legacyMigrationMeta"] = {
        "sourceShard": sid_b,
        "sourceKey": cid_mig,
        "sourceCanon": repo_b._canon_json(rec_mig_old.model_dump(mode="json")),
        "payloadCanon": repo_b._canon_json(mig_old_payload),
    }
    wm_payload = rec_wm_dur.model_dump(mode="json")
    wm_payload["_legacyMigrationMeta"] = {
        "sourceShard": "shard_07",
        "sourceKey": cid_wrong_meta,
        "sourceCanon": repo_b._canon_json(rec_wm_dur.model_dump(mode="json")),
        "payloadCanon": repo_b._canon_json(wm_payload),
    }
    repo_b._catalog_record_doc(db_b, sid_b, cid_mig).set(mig_old_payload)
    repo_b._catalog_record_doc(db_b, sid_b, cid_auth).set(rec_auth_dur.model_dump(mode="json"))
    repo_b._catalog_record_doc(db_b, sid_b, cid_wrong_meta).set(wm_payload)
    repo_b._catalog_col(db_b).document(sid_b).set({
        "shardId": sid_b,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 3,
        "canonicalIds": [cid_mig, cid_auth, cid_wrong_meta],
        "records": {
            cid_mig: rec_mig_new.model_dump(mode="json"),
            cid_auth: rec_auth_in.model_dump(mode="json"),
            cid_wrong_meta: rec_wm_in.model_dump(mode="json"),
        },
    })

    res_b = repo_b.migrate_legacy_catalog_shards()
    assert res_b["migratedShards"] == 1
    assert res_b["migratedRecords"] == 0  # upgraded/skipped, no new doc created
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_mig).get().to_dict()["title"] == "Inline Newer"
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_auth).get().to_dict()["title"] == "Authoritative Durable"
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_wrong_meta).get().to_dict()["title"] == "Other Owner Durable"

    # Subcase D: Exhaustion with >100 rollback targets triggers chunked rollback + unresolvedShards.
    db_d = SqliteFirestoreClient(":memory:")
    repo_d = EiV3Repository(prefix="pass12_overflow", db_override=db_d)
    sid_d = "shard_03"
    many_recs: Dict[str, Dict[str, Any]] = {}
    many_cids: List[str] = []
    n_idx = 9930000
    while len(many_cids) < 105:
        cand = f"imdb:tt{n_idx}"
        n_idx += 1
        if _shard_id_for_media_key(cand) == sid_d:
            many_cids.append(cand)
            many_recs[cand] = CatalogRecordV3(
                canonicalId=cand,
                mediaKey=f"moviebox:p12_ov_{len(many_cids)}",
                title="Orig",
                available=True,
            ).model_dump(mode="json")
    repo_d._catalog_col(db_d).document(sid_d).set({
        "shardId": sid_d,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": len(many_cids),
        "canonicalIds": list(many_cids),
        "records": many_recs,
    })
    orig_run_tx_d = repo_d._run_db_tx
    cnt_d = {"n": 0}

    def _mutate_all_105(db, fb_fs, fn):
        if getattr(fn, "__name__", "") == "_tx_update_manifest":
            cnt_d["n"] += 1
            sref = repo_d._catalog_col(db).document(sid_d)
            sdata = sref.get().to_dict()
            for k in many_cids:
                sdata["records"][k]["title"] = f"Live {cnt_d['n']}"
            sref.set(sdata, merge=False)
        return orig_run_tx_d(db, fb_fs, fn)

    monkeypatch.setattr(repo_d, "_run_db_tx", _mutate_all_105)
    res_d = repo_d.migrate_legacy_catalog_shards()
    assert cnt_d["n"] == 5
    assert sid_d in res_d["unresolvedShards"]
    assert res_d["migratedRecords"] == 0
    for k in many_cids:
        assert repo_d._catalog_record_doc(db_d, sid_d, k).get().exists is False


def test_pass12_concurrent_inline_deletion_not_resurrected(monkeypatch):
    """Pass 12 Finding 2: Concurrently deleted inline entries are never resurrected or orphaned."""
    from ei.v3_repository import _shard_id_for_media_key

    def _pick_cid_for(target_sid: str, start: int) -> str:
        for n in range(start, start + 1000):
            cand = f"imdb:tt{n}"
            if _shard_id_for_media_key(cand) == target_sid:
                return cand
        raise AssertionError(f"Could not find cid for {target_sid}")

    # Subcase A: Deleted BEFORE _tx_create_if_absent -> chunk aborted with zero writes.
    db_a = SqliteFirestoreClient(":memory:")
    repo_a = EiV3Repository(prefix="pass12_del_pre", db_override=db_a)
    sid_a = "shard_01"
    cid_a = _pick_cid_for(sid_a, 9940000)
    rec_a = CatalogRecordV3(canonicalId=cid_a, mediaKey="moviebox:p12_del_a", title="To Delete", available=True)
    repo_a._catalog_col(db_a).document(sid_a).set({
        "shardId": sid_a,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [cid_a],
        "records": {cid_a: rec_a.model_dump(mode="json")},
    })
    orig_tx_a = repo_a._run_db_tx
    inj_a = {"done": False}

    def _del_before_create(db, fb_fs, fn):
        if not inj_a["done"] and getattr(fn, "__name__", "") == "_tx_create_if_absent":
            inj_a["done"] = True
            sref = repo_a._catalog_col(db).document(sid_a)
            sdata = sref.get().to_dict()
            sdata["records"].pop(cid_a, None)
            sref.set(sdata, merge=False)
        return orig_tx_a(db, fb_fs, fn)

    monkeypatch.setattr(repo_a, "_run_db_tx", _del_before_create)
    res_a = repo_a.migrate_legacy_catalog_shards()
    assert inj_a["done"] is True
    assert res_a["migratedRecords"] == 0
    assert repo_a._catalog_record_doc(db_a, sid_a, cid_a).get().exists is False
    manifest_a = repo_a._catalog_col(db_a).document(sid_a).get().to_dict()
    assert cid_a not in manifest_a["records"]
    assert cid_a not in manifest_a["canonicalIds"]

    # Subcase B: Deleted BETWEEN _tx_create_if_absent and _tx_update_manifest -> rolled back cleanly.
    db_b = SqliteFirestoreClient(":memory:")
    repo_b = EiV3Repository(prefix="pass12_del_mid", db_override=db_b)
    sid_b = "shard_01"
    cid_b_del = _pick_cid_for(sid_b, 9940100)
    cid_b_auth = _pick_cid_for(sid_b, 9940200)
    rec_b_del = CatalogRecordV3(canonicalId=cid_b_del, mediaKey="moviebox:p12_del_b", title="Deleted Mid", available=True)
    rec_b_auth = CatalogRecordV3(canonicalId=cid_b_auth, mediaKey="moviebox:p12_auth_b", title="Auth Kept", available=True)
    repo_b._catalog_record_doc(db_b, sid_b, cid_b_auth).set(rec_b_auth.model_dump(mode="json"))
    repo_b._catalog_col(db_b).document(sid_b).set({
        "shardId": sid_b,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 2,
        "canonicalIds": [cid_b_del, cid_b_auth],
        "records": {
            cid_b_del: rec_b_del.model_dump(mode="json"),
            cid_b_auth: rec_b_auth.model_dump(mode="json"),
        },
    })
    orig_tx_b = repo_b._run_db_tx
    inj_b = {"done": False}

    def _del_before_manifest(db, fb_fs, fn):
        if not inj_b["done"] and getattr(fn, "__name__", "") == "_tx_update_manifest":
            inj_b["done"] = True
            sref = repo_b._catalog_col(db).document(sid_b)
            sdata = sref.get().to_dict()
            sdata["records"].pop(cid_b_del, None)
            sdata["records"].pop(cid_b_auth, None)
            sref.set(sdata, merge=False)
        return orig_tx_b(db, fb_fs, fn)

    monkeypatch.setattr(repo_b, "_run_db_tx", _del_before_manifest)
    res_b = repo_b.migrate_legacy_catalog_shards()
    assert inj_b["done"] is True
    assert res_b["migratedRecords"] == 0
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_b_del).get().exists is False
    # Authoritative durable doc without _legacyMigrationMeta MUST be preserved!
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_b_auth).get().to_dict()["title"] == "Auth Kept"
    manifest_b = repo_b._catalog_col(db_b).document(sid_b).get().to_dict()
    assert manifest_b["migratedToPerRecordDocs"] is True
    assert cid_b_del not in manifest_b["canonicalIds"]
    assert cid_b_auth in manifest_b["canonicalIds"]

    # Subcase C: Multi-chunk deletion race: chunk 1 writes doc A, chunk 2 detects deletion -> attempt 1 rolls back A.
    db_c = SqliteFirestoreClient(":memory:")
    repo_c = EiV3Repository(prefix="pass12_del_chunk", db_override=db_c)
    sid_c = "shard_04"
    cids_c: List[str] = []
    recs_c: Dict[str, Dict[str, Any]] = {}
    n_c = 9941000
    while len(cids_c) < 52:
        cand = f"imdb:tt{n_c}"
        n_c += 1
        if _shard_id_for_media_key(cand) == sid_c:
            cids_c.append(cand)
            recs_c[cand] = CatalogRecordV3(
                canonicalId=cand,
                mediaKey=f"moviebox:p12_chk_{len(cids_c)}",
                title=f"Item {len(cids_c)}",
                available=True,
            ).model_dump(mode="json")
    del_c = cids_c[0]
    repo_c._catalog_col(db_c).document(sid_c).set({
        "shardId": sid_c,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": len(cids_c),
        "canonicalIds": list(cids_c),
        "records": recs_c,
    })
    orig_tx_c = repo_c._run_db_tx
    create_calls_c = {"n": 0}

    def _del_between_chunks(db, fb_fs, fn):
        if getattr(fn, "__name__", "") == "_tx_create_if_absent":
            create_calls_c["n"] += 1
            if create_calls_c["n"] == 2:
                # Chunk 1 already committed del_c; delete it before chunk 2 runs.
                sref = repo_c._catalog_col(db).document(sid_c)
                sdata = sref.get().to_dict()
                sdata["records"].pop(del_c, None)
                sdata["records"].pop(cids_c[-1], None)
                sref.set(sdata, merge=False)
        return orig_tx_c(db, fb_fs, fn)

    monkeypatch.setattr(repo_c, "_run_db_tx", _del_between_chunks)
    res_c = repo_c.migrate_legacy_catalog_shards()
    assert res_c["migratedShards"] == 1
    assert res_c["migratedRecords"] == len(cids_c) - 2
    assert repo_c._catalog_record_doc(db_c, sid_c, del_c).get().exists is False
    assert repo_c._catalog_record_doc(db_c, sid_c, cids_c[-1]).get().exists is False
    manifest_c = repo_c._catalog_col(db_c).document(sid_c).get().to_dict()
    assert del_c not in manifest_c["canonicalIds"]
    assert cids_c[-1] not in manifest_c["canonicalIds"]

    # Subcase D: _rollback_orphaned_migration_docs refuses to delete if shardGenerations[sid] bumped.
    db_d = SqliteFirestoreClient(":memory:")
    repo_d = EiV3Repository(prefix="pass12_rb_gen", db_override=db_d)
    sid_d = "shard_05"
    cid_d = _pick_cid_for(sid_d, 9942000)
    rec_d = CatalogRecordV3(canonicalId=cid_d, mediaKey="moviebox:p12_rbg", title="Protected", available=True)
    d_payload = rec_d.model_dump(mode="json")
    d_payload["_legacyMigrationMeta"] = {
        "sourceShard": sid_d,
        "sourceKey": cid_d,
        "sourceCanon": repo_d._canon_json(rec_d.model_dump(mode="json")),
        "payloadCanon": repo_d._canon_json(d_payload),
    }
    repo_d._catalog_record_doc(db_d, sid_d, cid_d).set(d_payload)
    repo_d._catalog_col(db_d).document(sid_d).set({
        "shardId": sid_d,
        "schemaVersion": 3,
        "version": 2,
        "migratedToPerRecordDocs": True,
        "recordCount": 1,
        "canonicalIds": [cid_d],
        "records": {},
    })
    repo_d._global_meta_doc(db_d, "catalog_publish_state").set({
        "generation": 2,
        "shardGenerations": {sid_d: 2},
    })
    d_cnt, d_tgts = repo_d._rollback_orphaned_migration_docs(
        db_d, None, True, sid_d, {cid_d: [(sid_d, cid_d)]}, [cid_d], expected_shard_pub_gen=1
    )
    assert d_cnt == 0
    assert d_tgts == set()
    assert repo_d._catalog_record_doc(db_d, sid_d, cid_d).get().exists is True


def test_pass12_dest_only_manifest_preserves_unverified_inline_entries():
    """Pass 12 Finding 3: Destination-only manifest rebuild preserves ALL live inline entries verbatim."""
    from ei.v3_repository import _shard_id_for_media_key

    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="pass12_dest_inline", db_override=db)

    alias = "moviebox:p12_src_alias"
    target = "imdb:tt9950001"
    src_sid = _shard_id_for_media_key(alias)
    dest_sid = _shard_id_for_media_key(target)
    if src_sid == dest_sid:
        for n in range(9950002, 9951000):
            cand = f"imdb:tt{n}"
            if _shard_id_for_media_key(cand) != src_sid:
                target = cand
                dest_sid = _shard_id_for_media_key(cand)
                break
    assert src_sid != dest_sid

    rec_rescued = CatalogRecordV3(canonicalId=target, mediaKey="moviebox:p12_rescued_mk", title="Rescued From Src", available=True)
    rec_dest_live_same = CatalogRecordV3(canonicalId=target, mediaKey="moviebox:p12_rescued_mk", title="Newer Dest Inline Match", available=True)
    rec_dest_other = CatalogRecordV3(canonicalId="moviebox:p12_dest_other", mediaKey="moviebox:p12_dest_other", title="Other Dest Inline", available=True)

    repo._catalog_redirect_doc(db, alias).set({"fromCanonicalId": alias, "redirectTo": target, "canonicalId": target})
    repo._catalog_col(db).document(src_sid).set({
        "shardId": src_sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [alias],
        "records": {alias: rec_rescued.model_dump(mode="json")},
    })
    repo._catalog_col(db).document(dest_sid).set({
        "shardId": dest_sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 2,
        "canonicalIds": [target, rec_dest_other.canonicalId],
        "records": {
            target: rec_dest_live_same.model_dump(mode="json"),
            rec_dest_other.canonicalId: rec_dest_other.model_dump(mode="json"),
        },
    })

    # Migrate ONLY src_sid so dest_sid is rebuilt strictly as a destination-only shard.
    res = repo.migrate_legacy_catalog_shards(max_shards=1)
    assert res["migratedShards"] == 1
    assert repo._catalog_record_doc(db, dest_sid, target).get().exists is True
    dest_manifest = repo._catalog_col(db).document(dest_sid).get().to_dict()
    assert dest_manifest["migratedToPerRecordDocs"] is False
    assert dest_manifest["records"][target]["title"] == "Newer Dest Inline Match"
    assert dest_manifest["records"][rec_dest_other.canonicalId]["title"] == "Other Dest Inline"


def test_pass12_publish_gen_captured_before_stream_and_retries_on_mismatch(monkeypatch):
    """Pass 12 Finding 4: Concurrent publish after streaming triggers publish_gen_mismatch retry across all 3 paths."""
    from ei.v3_repository import _shard_id_for_media_key

    def _pick_cid_for(target_sid: str, start: int) -> str:
        for n in range(start, start + 1000):
            cand = f"imdb:tt{n}"
            if _shard_id_for_media_key(cand) == target_sid:
                return cand
        raise AssertionError(f"Could not find cid for {target_sid}")

    # Subcase A: Source manifest rebuild retries when shardGenerations[sid] bumps after stream.
    db_a = SqliteFirestoreClient(":memory:")
    repo_a = EiV3Repository(prefix="pass12_pub_src", db_override=db_a)
    sid_a = "shard_01"
    cid_a = _pick_cid_for(sid_a, 9960000)
    cid_a_new = _pick_cid_for(sid_a, 9960100)
    rec_a = CatalogRecordV3(canonicalId=cid_a, mediaKey="moviebox:p12_pa", title="A", available=True)
    rec_a_new = CatalogRecordV3(canonicalId=cid_a_new, mediaKey="moviebox:p12_pa_new", title="Concurrent Pub", available=True)
    repo_a._catalog_col(db_a).document(sid_a).set({
        "shardId": sid_a,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [cid_a],
        "records": {cid_a: rec_a.model_dump(mode="json")},
    })
    orig_tx_a = repo_a._run_db_tx
    inj_a = {"done": False}

    def _bump_pub_before_src_manifest(db, fb_fs, fn):
        if not inj_a["done"] and getattr(fn, "__name__", "") == "_tx_update_manifest":
            inj_a["done"] = True
            repo_a._catalog_record_doc(db, sid_a, cid_a_new).set(rec_a_new.model_dump(mode="json"))
            repo_a._global_meta_doc(db, "catalog_publish_state").set({
                "generation": 1,
                "shardGenerations": {sid_a: 1},
            })
        return orig_tx_a(db, fb_fs, fn)

    monkeypatch.setattr(repo_a, "_run_db_tx", _bump_pub_before_src_manifest)
    res_a = repo_a.migrate_legacy_catalog_shards()
    assert inj_a["done"] is True
    assert res_a["migratedShards"] == 1
    manifest_a = repo_a._catalog_col(db_a).document(sid_a).get().to_dict()
    assert cid_a_new in manifest_a["canonicalIds"]
    assert manifest_a["publishGeneration"] == 2
    pub_a = repo_a._global_meta_doc(db_a, "catalog_publish_state").get().to_dict()
    assert pub_a["generation"] == 2
    assert pub_a["shardGenerations"][sid_a] == 2

    # Subcase B: Destination-only manifest rebuild retries on publish_gen_mismatch.
    db_b = SqliteFirestoreClient(":memory:")
    repo_b = EiV3Repository(prefix="pass12_pub_dest", db_override=db_b)
    alias_b = "moviebox:p12_pb_alias"
    target_b = "imdb:tt9961001"
    src_sid_b = _shard_id_for_media_key(alias_b)
    dest_sid_b = _shard_id_for_media_key(target_b)
    if src_sid_b == dest_sid_b:
        for n in range(9961002, 9962000):
            cand = f"imdb:tt{n}"
            if _shard_id_for_media_key(cand) != src_sid_b:
                target_b = cand
                dest_sid_b = _shard_id_for_media_key(cand)
                break
    cid_b_extra = _pick_cid_for(dest_sid_b, 9962100)
    rec_b = CatalogRecordV3(canonicalId=target_b, mediaKey="moviebox:p12_pb", title="B", available=True)
    rec_b_extra = CatalogRecordV3(canonicalId=cid_b_extra, mediaKey="moviebox:p12_pb_x", title="Dest Extra", available=True)
    repo_b._catalog_redirect_doc(db_b, alias_b).set({"fromCanonicalId": alias_b, "redirectTo": target_b, "canonicalId": target_b})
    repo_b._catalog_col(db_b).document(src_sid_b).set({
        "shardId": src_sid_b,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [alias_b],
        "records": {alias_b: rec_b.model_dump(mode="json")},
    })
    orig_tx_b = repo_b._run_db_tx
    inj_b = {"done": False}

    def _bump_pub_before_dest_manifest(db, fb_fs, fn):
        if not inj_b["done"] and getattr(fn, "__name__", "") == "_tx_update_dest_manifest":
            inj_b["done"] = True
            repo_b._catalog_record_doc(db, dest_sid_b, cid_b_extra).set(rec_b_extra.model_dump(mode="json"))
            pm_ref = repo_b._global_meta_doc(db, "catalog_publish_state")
            pm = pm_ref.get().to_dict() or {"generation": 0, "shardGenerations": {}}
            sgs = dict(pm.get("shardGenerations") or {})
            sgs[dest_sid_b] = int(sgs.get(dest_sid_b) or 0) + 1
            pm_ref.set({"generation": int(pm.get("generation") or 0) + 1, "shardGenerations": sgs})
        return orig_tx_b(db, fb_fs, fn)

    monkeypatch.setattr(repo_b, "_run_db_tx", _bump_pub_before_dest_manifest)
    repo_b.migrate_legacy_catalog_shards()
    assert inj_b["done"] is True
    dest_manifest_b = repo_b._catalog_col(db_b).document(dest_sid_b).get().to_dict()
    assert cid_b_extra in dest_manifest_b["canonicalIds"]
    assert target_b in dest_manifest_b["canonicalIds"]

    # Subcase C: serving_pool rebuild retries on publish_gen_mismatch and includes concurrent record.
    db_c = SqliteFirestoreClient(":memory:")
    repo_c = EiV3Repository(prefix="pass12_pub_pool", db_override=db_c)
    sid_c = "shard_06"
    cid_c = _pick_cid_for(sid_c, 9963000)
    cid_c_new = _pick_cid_for(sid_c, 9963100)
    rec_c = CatalogRecordV3(canonicalId=cid_c, mediaKey="moviebox:p12_pc", title="C", available=True)
    rec_c_new = CatalogRecordV3(canonicalId=cid_c_new, mediaKey="moviebox:p12_pc_new", title="Pool Concurrent", available=True)
    repo_c._catalog_col(db_c).document(sid_c).set({
        "shardId": sid_c,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [cid_c],
        "records": {cid_c: rec_c.model_dump(mode="json")},
    })
    repo_c._catalog_col(db_c).document("serving_pool").set({"records": [], "publishGeneration": 0})
    orig_tx_c = repo_c._run_db_tx
    inj_c = {"done": False}

    def _bump_pub_before_pool(db, fb_fs, fn):
        if not inj_c["done"] and getattr(fn, "__name__", "") == "_tx_pub_pool":
            inj_c["done"] = True
            repo_c._catalog_record_doc(db, sid_c, cid_c_new).set(rec_c_new.model_dump(mode="json"))
            pm_ref = repo_c._global_meta_doc(db, "catalog_publish_state")
            pm = pm_ref.get().to_dict() or {"generation": 0, "shardGenerations": {}}
            sgs = dict(pm.get("shardGenerations") or {})
            sgs[sid_c] = int(sgs.get(sid_c) or 0) + 1
            pm_ref.set({"generation": int(pm.get("generation") or 0) + 1, "shardGenerations": sgs})
        return orig_tx_c(db, fb_fs, fn)

    monkeypatch.setattr(repo_c, "_run_db_tx", _bump_pub_before_pool)
    repo_c.migrate_legacy_catalog_shards()
    assert inj_c["done"] is True
    pool_c = repo_c._catalog_col(db_c).document("serving_pool").get().to_dict()
    pool_ids_c = {r["canonicalId"] for r in pool_c["records"]}
    assert cid_c in pool_ids_c
    assert cid_c_new in pool_ids_c


def test_pass12_batch_get_canonical_shard_order_and_non_tx_cand_keying(monkeypatch):
    """Pass 12 Finding 5: Out-of-order _batch_get responses preserve canonical shard order and doc-path keying."""
    from ei.v3_repository import _shard_id_for_media_key

    def _pick_cid_for(target_sid: str, start: int) -> str:
        for n in range(start, start + 1000):
            cand = f"imdb:tt{n}"
            if _shard_id_for_media_key(cand) == target_sid:
                return cand
        raise AssertionError(f"Could not find cid for {target_sid}")

    # Subcase A: _batch_get returns shards reversed -> pagination processes shard_00, shard_01, shard_02 strictly.
    db_a = SqliteFirestoreClient(":memory:")
    repo_a = EiV3Repository(prefix="pass12_order", db_override=db_a)
    sids_cids = {
        s: _pick_cid_for(s, 9970000 + i * 500)
        for i, s in enumerate(["shard_00", "shard_01", "shard_02"])
    }
    for s, c in sids_cids.items():
        repo_a._catalog_col(db_a).document(s).set({
            "shardId": s,
            "schemaVersion": 3,
            "version": 1,
            "migratedToPerRecordDocs": False,
            "recordCount": 1,
            "canonicalIds": [c],
            "records": {
                c: CatalogRecordV3(canonicalId=c, mediaKey=f"moviebox:p12_ord_{s}", title=f"Title {s}", available=True).model_dump(mode="json")
            },
        })

    orig_batch_get = repo_a._batch_get
    monkeypatch.setattr(repo_a, "_batch_get", lambda db, refs: list(reversed(orig_batch_get(db, refs))))

    r1 = repo_a.migrate_legacy_catalog_shards(max_shards=1)
    assert r1["nextCursor"] == "shard_00"
    assert r1["hasMore"] is True
    assert repo_a._catalog_record_doc(db_a, "shard_00", sids_cids["shard_00"]).get().exists is True
    assert repo_a._catalog_record_doc(db_a, "shard_01", sids_cids["shard_01"]).get().exists is False
    assert repo_a._catalog_record_doc(db_a, "shard_02", sids_cids["shard_02"]).get().exists is False

    r2 = repo_a.migrate_legacy_catalog_shards(max_shards=1, start_after_shard=r1["nextCursor"])
    assert r2["nextCursor"] == "shard_01"
    assert r2["hasMore"] is True
    assert repo_a._catalog_record_doc(db_a, "shard_01", sids_cids["shard_01"]).get().exists is True
    assert repo_a._catalog_record_doc(db_a, "shard_02", sids_cids["shard_02"]).get().exists is False

    r3 = repo_a.migrate_legacy_catalog_shards(max_shards=1, start_after_shard=r2["nextCursor"])
    assert r3["nextCursor"] is None
    assert r3["hasMore"] is False
    assert repo_a._catalog_record_doc(db_a, "shard_02", sids_cids["shard_02"]).get().exists is True

    # Subcase B: Non-tx fallback with out-of-order cand_snaps does NOT overwrite authoritative durable doc.
    db_b = SqliteFirestoreClient(":memory:")
    repo_b = EiV3Repository(prefix="pass12_ntx_key", db_override=db_b)
    sid_b = "shard_00"
    cid_b1 = _pick_cid_for(sid_b, 9975000)
    cid_b2 = _pick_cid_for(sid_b, 9975500)
    rec_b1_auth = CatalogRecordV3(canonicalId=cid_b1, mediaKey="moviebox:p12_ntx_1", title="Auth B1", available=True)
    rec_b1_in = CatalogRecordV3(canonicalId=cid_b1, mediaKey="moviebox:p12_ntx_1", title="Stale Inline B1", available=True)
    rec_b2_in = CatalogRecordV3(canonicalId=cid_b2, mediaKey="moviebox:p12_ntx_2", title="New Inline B2", available=True)
    repo_b._catalog_record_doc(db_b, sid_b, cid_b1).set(rec_b1_auth.model_dump(mode="json"))
    repo_b._catalog_col(db_b).document(sid_b).set({
        "shardId": sid_b,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 2,
        "canonicalIds": [cid_b1, cid_b2],
        "records": {
            cid_b1: rec_b1_in.model_dump(mode="json"),
            cid_b2: rec_b2_in.model_dump(mode="json"),
        },
    })

    # Force non-tx fallback via wrapper lacking sql_transaction while returning reversed get_all snapshots.
    orig_bg_b = repo_b._batch_get
    monkeypatch.setattr(repo_b, "_batch_get", lambda db, refs: list(reversed(orig_bg_b(db, refs))))

    class _NoTxDbWrapper:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name in ("transaction", "sql_transaction"):
                raise AttributeError(name)
            return getattr(self._inner, name)

    monkeypatch.setattr(repo_b, "_require_db", lambda: _NoTxDbWrapper(db_b))
    res_b = repo_b.migrate_legacy_catalog_shards()
    assert res_b["migratedShards"] == 1
    assert res_b["migratedRecords"] == 1
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_b1).get().to_dict()["title"] == "Auth B1"
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_b2).get().to_dict()["title"] == "New Inline B2"


# ---------------------------------------------------------------------------
# Pass 13 Review Fixes (PR #16) Regression Tests
# ---------------------------------------------------------------------------


def test_pass13_payload_canon_blocks_overwrite_and_rollback_after_authoritative_merge():
    """Pass 13 Finding 1: Authoritative merge/update keeping _legacyMigrationMeta changes payloadCanon -> protected."""
    from ei.v3_repository import _shard_id_for_media_key

    def _pick_cid_for(target_sid: str, start: int) -> str:
        for n in range(start, start + 1000):
            cand = f"imdb:tt{n}"
            if _shard_id_for_media_key(cand) == target_sid:
                return cand
        raise AssertionError(f"Could not find cid for {target_sid}")

    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="pass13_payload_canon", db_override=db)
    sid = "shard_02"
    cid_merged = _pick_cid_for(sid, 9980100)
    cid_missing_fp = _pick_cid_for(sid, 9980200)
    cid_untouched = _pick_cid_for(sid, 9980300)

    rec_merged_orig = CatalogRecordV3(canonicalId=cid_merged, mediaKey="moviebox:p13_m", title="Orig", available=True)
    rec_merged_inline = CatalogRecordV3(canonicalId=cid_merged, mediaKey="moviebox:p13_m", title="Stale Inline", available=True)
    merged_doc = rec_merged_orig.model_dump(mode="json")
    orig_canon = repo._canon_json(merged_doc)
    merged_doc["_legacyMigrationMeta"] = {
        "sourceShard": sid,
        "sourceKey": cid_merged,
        "sourceCanon": orig_canon,
        "payloadCanon": orig_canon,
    }
    # Simulate an authoritative merge/field-level update that kept _legacyMigrationMeta intact.
    merged_doc["title"] = "Authoritative Merged Title"

    rec_missing_fp_dur = CatalogRecordV3(canonicalId=cid_missing_fp, mediaKey="moviebox:p13_mfp", title="Legacy No FP", available=True)
    rec_missing_fp_in = CatalogRecordV3(canonicalId=cid_missing_fp, mediaKey="moviebox:p13_mfp", title="Inline Overwrite Attempt", available=True)
    missing_fp_doc = rec_missing_fp_dur.model_dump(mode="json")
    missing_fp_doc["_legacyMigrationMeta"] = {
        "sourceShard": sid,
        "sourceKey": cid_missing_fp,
        "sourceCanon": repo._canon_json(missing_fp_doc),
    }

    rec_untouched_old = CatalogRecordV3(canonicalId=cid_untouched, mediaKey="moviebox:p13_u", title="Untouched Old", available=True)
    rec_untouched_new = CatalogRecordV3(canonicalId=cid_untouched, mediaKey="moviebox:p13_u", title="Untouched Upgraded", available=True)
    untouched_doc = rec_untouched_old.model_dump(mode="json")
    untouched_canon = repo._canon_json(untouched_doc)
    untouched_doc["_legacyMigrationMeta"] = {
        "sourceShard": sid,
        "sourceKey": cid_untouched,
        "sourceCanon": untouched_canon,
        "payloadCanon": untouched_canon,
    }

    repo._catalog_record_doc(db, sid, cid_merged).set(merged_doc)
    repo._catalog_record_doc(db, sid, cid_missing_fp).set(missing_fp_doc)
    repo._catalog_record_doc(db, sid, cid_untouched).set(untouched_doc)

    # Direct helper check: mutated payload and missing/empty payloadCanon return None; untouched matches.
    assert repo._legacy_migration_meta_matches(merged_doc, sid, cid_merged) is None
    assert repo._legacy_migration_meta_matches(missing_fp_doc, sid, cid_missing_fp) is None
    empty_fp_doc = dict(missing_fp_doc)
    empty_fp_doc["_legacyMigrationMeta"] = dict(missing_fp_doc["_legacyMigrationMeta"], payloadCanon="")
    assert repo._legacy_migration_meta_matches(empty_fp_doc, sid, cid_missing_fp) is None
    assert repo._legacy_migration_meta_matches(untouched_doc, sid, cid_untouched) is not None

    repo._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 3,
        "canonicalIds": [cid_merged, cid_missing_fp, cid_untouched],
        "records": {
            cid_merged: rec_merged_inline.model_dump(mode="json"),
            cid_missing_fp: rec_missing_fp_in.model_dump(mode="json"),
            cid_untouched: rec_untouched_new.model_dump(mode="json"),
        },
    })

    # Migration must upgrade ONLY untouched doc and never overwrite merged/missing-fp docs.
    res = repo.migrate_legacy_catalog_shards()
    assert res["migratedShards"] == 1
    assert repo._catalog_record_doc(db, sid, cid_merged).get().to_dict()["title"] == "Authoritative Merged Title"
    assert repo._catalog_record_doc(db, sid, cid_missing_fp).get().to_dict()["title"] == "Legacy No FP"
    upgraded_u = repo._catalog_record_doc(db, sid, cid_untouched).get().to_dict()
    assert upgraded_u["title"] == "Untouched Upgraded"
    assert isinstance(upgraded_u["_legacyMigrationMeta"].get("payloadCanon"), str)
    assert repo._legacy_migration_meta_matches(upgraded_u, sid, cid_untouched) is not None

    # Rollback must also refuse to delete merged/missing-fp docs even when source inline keys vanish.
    repo._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 2,
        "migratedToPerRecordDocs": True,
        "recordCount": 0,
        "canonicalIds": [],
        "records": {},
    })
    _pg, psgs = repo._read_catalog_publish_state(db)
    del_n, del_tgts = repo._rollback_orphaned_migration_docs(
        db,
        None,
        True,
        sid,
        {
            cid_merged: [(sid, cid_merged)],
            cid_missing_fp: [(sid, cid_missing_fp)],
            cid_untouched: [(sid, cid_untouched)],
        },
        [cid_merged, cid_missing_fp, cid_untouched],
        psgs.get(sid, 0),
        changed_src_keys=[cid_merged, cid_missing_fp, cid_untouched],
    )
    assert del_n == 1
    assert del_tgts == {(sid, cid_untouched)}
    assert repo._catalog_record_doc(db, sid, cid_merged).get().exists is True
    assert repo._catalog_record_doc(db, sid, cid_missing_fp).get().exists is True
    assert repo._catalog_record_doc(db, sid, cid_untouched).get().exists is False


def test_pass13_final_exhaustion_rollback_on_inline_and_redirect_aborts(monkeypatch):
    """Pass 13 Finding 2: Final create/manifest exhaustion reconciles missing, changed, and redirected keys."""
    from ei.v3_repository import _shard_id_for_media_key

    def _pick_cids_for(target_sid: str, start: int, count: int) -> List[str]:
        out: List[str] = []
        n = start
        while len(out) < count:
            cand = f"imdb:tt{n}"
            n += 1
            if _shard_id_for_media_key(cand) == target_sid:
                out.append(cand)
        return out

    # Subcase A: inline_aborted on final create attempt rolls back changed inline doc so durable load sees latest inline.
    db_a = SqliteFirestoreClient(":memory:")
    repo_a = EiV3Repository(prefix="pass13_inline_exhaust", db_override=db_a)
    sid_a = "shard_03"
    cids_a = _pick_cids_for(sid_a, 9981000, 52)
    cid_changed = cids_a[0]
    cid_keep = cids_a[1]
    cid_auth = cids_a[2]
    cid_trigger = cids_a[-1]  # chunk 2

    recs_a = {
        c: CatalogRecordV3(canonicalId=c, mediaKey=f"moviebox:p13_ia_{i}", title=f"Old {i}", available=True).model_dump(mode="json")
        for i, c in enumerate(cids_a)
    }
    auth_rec = CatalogRecordV3(canonicalId=cid_auth, mediaKey="moviebox:p13_ia_auth", title="Auth Preserved", available=True)
    repo_a._catalog_record_doc(db_a, sid_a, cid_auth).set(auth_rec.model_dump(mode="json"))
    repo_a._catalog_col(db_a).document(sid_a).set({
        "shardId": sid_a,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": len(cids_a),
        "canonicalIds": list(cids_a),
        "records": recs_a,
    })

    orig_tx_a = repo_a._run_db_tx
    create_calls_a = {"n": 0}

    def _inline_abort_tx_a(db, fb_fs, fn):
        if getattr(fn, "__name__", "") == "_tx_create_if_absent":
            create_calls_a["n"] += 1
            # Chunk 1 commits normally (creating cid_changed & cid_keep), then chunk 2 hits inline_changed.
            if create_calls_a["n"] % 2 == 0:
                mref = repo_a._catalog_col(db).document(sid_a)
                mdata = mref.get().to_dict()
                if create_calls_a["n"] == 10:
                    mdata["records"][cid_changed]["title"] = "Latest Inline Title"
                mdata["records"][cid_trigger]["title"] = f"Trigger Rev {create_calls_a['n']}"
                mref.set(mdata)
        return orig_tx_a(db, fb_fs, fn)

    monkeypatch.setattr(repo_a, "_run_db_tx", _inline_abort_tx_a)
    res_a = repo_a.migrate_legacy_catalog_shards()
    assert res_a["unresolvedShards"] == [sid_a]
    assert res_a["retryable"] is True
    assert repo_a._catalog_record_doc(db_a, sid_a, cid_changed).get().exists is False
    assert repo_a._catalog_record_doc(db_a, sid_a, cid_keep).get().exists is True
    assert repo_a._catalog_record_doc(db_a, sid_a, cid_auth).get().to_dict()["title"] == "Auth Preserved"
    loaded_a, _ = repo_a._load_durable_catalog_shards_from_db(db_a)
    assert loaded_a[sid_a].records[cid_changed].title == "Latest Inline Title"

    # Subcase B: redirect_aborted on final create attempt rolls back changed AND redirected migration docs.
    db_b = SqliteFirestoreClient(":memory:")
    repo_b = EiV3Repository(prefix="pass13_redir_exhaust", db_override=db_b)
    sid_b = "shard_04"
    cids_b = _pick_cids_for(sid_b, 9982000, 52)
    cid_b_chg = cids_b[0]
    cid_b_red = cids_b[1]
    cid_b_keep = cids_b[2]
    cid_b_auth = cids_b[3]
    red_target = "imdb:tt9982999"

    recs_b = {
        c: CatalogRecordV3(canonicalId=c, mediaKey=f"moviebox:p13_rb_{i}", title=f"OldB {i}", available=True).model_dump(mode="json")
        for i, c in enumerate(cids_b)
    }
    auth_rec_b = CatalogRecordV3(canonicalId=cid_b_auth, mediaKey="moviebox:p13_rb_auth", title="AuthB Preserved", available=True)
    repo_b._catalog_record_doc(db_b, sid_b, cid_b_auth).set(auth_rec_b.model_dump(mode="json"))
    repo_b._catalog_col(db_b).document(sid_b).set({
        "shardId": sid_b,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": len(cids_b),
        "canonicalIds": list(cids_b),
        "records": recs_b,
    })

    orig_tx_b = repo_b._run_db_tx
    create_calls_b = {"n": 0}
    redir_gen_b = {"g": 0}

    def _redir_abort_tx_b(db, fb_fs, fn):
        if getattr(fn, "__name__", "") == "_tx_create_if_absent":
            create_calls_b["n"] += 1
            if create_calls_b["n"] % 2 == 0:
                if create_calls_b["n"] == 10:
                    mref = repo_b._catalog_col(db).document(sid_b)
                    mdata = mref.get().to_dict()
                    mdata["records"][cid_b_chg]["title"] = "Latest Inline B"
                    mref.set(mdata)
                    repo_b._catalog_redirect_doc(db, cid_b_red).set({
                        "fromCanonicalId": cid_b_red,
                        "redirectTo": red_target,
                        "canonicalId": red_target,
                    })
                redir_gen_b["g"] += 1
                repo_b._catalog_redirect_meta_doc(db).set({"redirectGeneration": redir_gen_b["g"]})
        return orig_tx_b(db, fb_fs, fn)

    monkeypatch.setattr(repo_b, "_run_db_tx", _redir_abort_tx_b)
    res_b = repo_b.migrate_legacy_catalog_shards()
    assert res_b["unresolvedShards"] == [sid_b]
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_b_chg).get().exists is False
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_b_red).get().exists is False
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_b_keep).get().exists is True
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_b_auth).get().to_dict()["title"] == "AuthB Preserved"
    loaded_b, _ = repo_b._load_durable_catalog_shards_from_db(db_b)
    assert loaded_b[sid_b].records[cid_b_chg].title == "Latest Inline B"

    # Subcase C: _tx_update_manifest exhausting on publish_gen_mismatch reconciles changed docs too.
    db_c = SqliteFirestoreClient(":memory:")
    repo_c = EiV3Repository(prefix="pass13_manifest_exhaust", db_override=db_c)
    sid_c = "shard_05"
    cid_c_chg = _pick_cids_for(sid_c, 9983000, 1)[0]
    rec_c = CatalogRecordV3(canonicalId=cid_c_chg, mediaKey="moviebox:p13_mc", title="OldC", available=True)
    repo_c._catalog_col(db_c).document(sid_c).set({
        "shardId": sid_c,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [cid_c_chg],
        "records": {cid_c_chg: rec_c.model_dump(mode="json")},
    })

    orig_tx_c = repo_c._run_db_tx
    pub_gen_c = {"g": 0}

    def _pub_mismatch_tx_c(db, fb_fs, fn):
        if getattr(fn, "__name__", "") == "_tx_update_manifest":
            pub_gen_c["g"] += 1
            if pub_gen_c["g"] == 5:
                mref = repo_c._catalog_col(db).document(sid_c)
                mdata = mref.get().to_dict()
                mdata["records"][cid_c_chg]["title"] = "Latest Inline C"
                mref.set(mdata)
            repo_c._global_meta_doc(db, "catalog_publish_state").set({
                "generation": pub_gen_c["g"],
                "shardGenerations": {sid_c: pub_gen_c["g"]},
            })
        return orig_tx_c(db, fb_fs, fn)

    monkeypatch.setattr(repo_c, "_run_db_tx", _pub_mismatch_tx_c)
    res_c = repo_c.migrate_legacy_catalog_shards()
    assert res_c["unresolvedShards"] == [sid_c]
    assert repo_c._catalog_record_doc(db_c, sid_c, cid_c_chg).get().exists is False
    loaded_c, _ = repo_c._load_durable_catalog_shards_from_db(db_c)
    assert loaded_c[sid_c].records[cid_c_chg].title == "Latest Inline C"


def test_pass13_serving_pool_exhaustion_retryable_and_repair_on_rerun(monkeypatch):
    """Pass 13 Finding 3: serving_pool exhaustion reports retryable failure; rerun repairs even with 0 shards left."""
    from ei import v3_routes
    from ei.v3_repository import _shard_id_for_media_key
    from ei.v3_routes import post_admin_catalog_migrate_v3

    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="pass13_pool_retry", db_override=db)

    alias = "moviebox:p13_pool_alias"
    target = "imdb:tt9984001"
    src_sid = _shard_id_for_media_key(alias)
    dest_sid = _shard_id_for_media_key(target)
    if src_sid == dest_sid:
        for n in range(9984002, 9985000):
            cand = f"imdb:tt{n}"
            if _shard_id_for_media_key(cand) != src_sid:
                target = cand
                dest_sid = _shard_id_for_media_key(cand)
                break

    rec_rescued = CatalogRecordV3(canonicalId=target, mediaKey="moviebox:p13_pool_mk", title="Rescued Pool Title", available=True)
    repo._catalog_redirect_doc(db, alias).set({"fromCanonicalId": alias, "redirectTo": target, "canonicalId": target})
    repo._catalog_col(db).document(src_sid).set({
        "shardId": src_sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [alias],
        "records": {alias: rec_rescued.model_dump(mode="json")},
    })
    repo._catalog_col(db).document("serving_pool").set({"records": [], "publishGeneration": 0})

    orig_tx = repo._run_db_tx
    fail_pool = {"active": True}

    def _always_conflict_pool(db_, fb_fs, fn):
        if fail_pool["active"] and getattr(fn, "__name__", "") == "_tx_pub_pool":
            pm_ref = repo._global_meta_doc(db_, "catalog_publish_state")
            pm = pm_ref.get().to_dict() or {"generation": 0, "shardGenerations": {}}
            pm_ref.set({
                "generation": int(pm.get("generation") or 0) + 1,
                "shardGenerations": dict(pm.get("shardGenerations") or {}),
                "servingPoolRebuildNeeded": True,
            })
        return orig_tx(db_, fb_fs, fn)

    monkeypatch.setattr(repo, "_run_db_tx", _always_conflict_pool)

    # First run migrates shards, fails serving_pool retries, and reports retryable failure.
    r1 = repo.migrate_legacy_catalog_shards()
    assert r1["migratedShards"] == 1
    assert r1["servingPoolUpdated"] is False
    assert r1["servingPoolRebuildFailed"] is True
    assert r1["hasMore"] is True
    assert r1["retryable"] is True
    pm1 = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert pm1.get("servingPoolRebuildNeeded") is True
    assert repo._catalog_col(db).document("serving_pool").get().to_dict()["records"] == []

    # Second run (0 shards need migration, even past final shard cursor!) repairs serving_pool.
    fail_pool["active"] = False
    r2 = repo.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert r2["migratedShards"] == 0
    assert r2["migratedRecords"] == 0
    assert r2["servingPoolUpdated"] is True
    assert r2["servingPoolRebuildFailed"] is False
    assert r2["hasMore"] is False
    assert r2["retryable"] is False
    pm2 = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert pm2.get("servingPoolRebuildNeeded") is False
    pool_after = repo._catalog_col(db).document("serving_pool").get().to_dict()
    assert target in {r["canonicalId"] for r in pool_after["records"]}

    # Route forwards rebuildServingPool=True even when 0 shards need migration and flag is False.
    orig_get_repo = v3_routes.get_ei_v3_repository
    v3_routes.get_ei_v3_repository = lambda: repo
    try:
        r3 = post_admin_catalog_migrate_v3(maxShards=1, startAfterShard=None, rebuildServingPool=True, _=None)
    finally:
        v3_routes.get_ei_v3_repository = orig_get_repo
    assert r3["migratedShards"] == 0
    assert r3["servingPoolUpdated"] is True
    assert r3["servingPoolRebuildFailed"] is False
    assert r3["hasMore"] is False
    assert r3["retryable"] is False

    # Stale publishGeneration alone (with servingPoolRebuildNeeded=False) also triggers pool repair.
    pm_ref = repo._global_meta_doc(db, "catalog_publish_state")
    pm_cur = pm_ref.get().to_dict()
    pm_ref.set({
        "generation": int(pm_cur["generation"]) + 1,
        "shardGenerations": dict(pm_cur["shardGenerations"]),
        "servingPoolRebuildNeeded": False,
    })
    r4 = repo.migrate_legacy_catalog_shards()
    assert r4["migratedShards"] == 0
    assert r4["servingPoolUpdated"] is True
    assert r4["servingPoolRebuildFailed"] is False


# ---------------------------------------------------------------------------
# Pass 14 Review Fixes (PR #16) Regression Tests
# ---------------------------------------------------------------------------


def test_pass14_rollback_checks_source_key_live_redirects_and_chains(monkeypatch):
    """Pass 14 Finding 1: Rollback checks source key sk live redirect chains (tx & non-tx) including multi-hop, cycle, max_hops, and deleted redirects."""
    from ei.v3_repository import _shard_id_for_media_key

    def _pick_cid_for(target_sid: str, start: int) -> str:
        for n in range(start, start + 1000):
            cand = f"imdb:tt{n}"
            if _shard_id_for_media_key(cand) == target_sid:
                return cand
        raise AssertionError(f"Could not find cid for {target_sid}")

    def _make_mig_doc(repo: EiV3Repository, src_sid: str, sk: str, dc: str, title: str):
        rec = CatalogRecordV3(canonicalId=dc, mediaKey=f"moviebox:p14_{dc}", title=title, available=True)
        payload = rec.model_dump(mode="json")
        src_canon = repo._canon_json(payload)
        payload["_legacyMigrationMeta"] = {
            "sourceShard": src_sid,
            "sourceKey": sk,
            "sourceCanon": src_canon,
            "payloadCanon": src_canon,
        }
        return payload

    for supports_tx in (True, False):
        db = SqliteFirestoreClient(":memory:")
        repo = EiV3Repository(prefix=f"pass14_sk_redir_{int(supports_tx)}", db_override=db)
        src_sid = "shard_01"
        dest_sid = "shard_05"

        dc_direct_redir = _pick_cid_for(dest_sid, 9991000)
        dc_multihop_redir = _pick_cid_for(dest_sid, 9991100)
        dc_deleted_redir = _pick_cid_for(dest_sid, 9991200)
        dc_cycle_redir = _pick_cid_for(dest_sid, 9991300)
        dc_valid_multihop = _pick_cid_for(dest_sid, 9991400)
        dc_over_hops = _pick_cid_for(dest_sid, 9991500)
        dc_self_redir = _pick_cid_for(src_sid, 9991600)
        dc_self_clean = _pick_cid_for(src_sid, 9991700)

        sk_direct = "moviebox:p14_sk_direct"
        sk_multi = "moviebox:p14_sk_multi"
        sk_deleted = "moviebox:p14_sk_deleted"
        sk_cycle = "moviebox:p14_sk_cycle"
        sk_valid_multi = "moviebox:p14_sk_valid_multi"
        sk_over = "moviebox:p14_h0"

        docs = {
            sk_direct: (dest_sid, dc_direct_redir, _make_mig_doc(repo, src_sid, sk_direct, dc_direct_redir, "Direct Redir")),
            sk_multi: (dest_sid, dc_multihop_redir, _make_mig_doc(repo, src_sid, sk_multi, dc_multihop_redir, "Multi Redir")),
            sk_deleted: (dest_sid, dc_deleted_redir, _make_mig_doc(repo, src_sid, sk_deleted, dc_deleted_redir, "Deleted Redir")),
            sk_cycle: (dest_sid, dc_cycle_redir, _make_mig_doc(repo, src_sid, sk_cycle, dc_cycle_redir, "Cycle Redir")),
            sk_valid_multi: (dest_sid, dc_valid_multihop, _make_mig_doc(repo, src_sid, sk_valid_multi, dc_valid_multihop, "Valid Multi")),
            sk_over: (dest_sid, dc_over_hops, _make_mig_doc(repo, src_sid, sk_over, dc_over_hops, "Over Hops")),
            dc_self_redir: (src_sid, dc_self_redir, _make_mig_doc(repo, src_sid, dc_self_redir, dc_self_redir, "Self Redir")),
            dc_self_clean: (src_sid, dc_self_clean, _make_mig_doc(repo, src_sid, dc_self_clean, dc_self_clean, "Self Clean")),
        }

        inline_records = {}
        targets_by_src = {}
        for sk, (ds, dc, payload) in docs.items():
            repo._catalog_record_doc(db, ds, dc).set(payload)
            inline_records[sk] = {k: v for k, v in payload.items() if k != "_legacyMigrationMeta"}
            targets_by_src[sk] = [(ds, dc)]

        repo._catalog_col(db).document(src_sid).set({
            "shardId": src_sid,
            "schemaVersion": 3,
            "version": 1,
            "migratedToPerRecordDocs": False,
            "recordCount": len(inline_records),
            "canonicalIds": list(inline_records.keys()),
            "records": inline_records,
        })

        # Redirects are ONLY on source keys (none on dc/canonicalId/mediaKey).
        repo._catalog_redirect_doc(db, sk_direct).set({"fromCanonicalId": sk_direct, "redirectTo": "imdb:tt9999001"})
        repo._catalog_redirect_doc(db, sk_multi).set({"fromCanonicalId": sk_multi, "redirectTo": "moviebox:p14_hop_x"})
        repo._catalog_redirect_doc(db, "moviebox:p14_hop_x").set({"fromCanonicalId": "moviebox:p14_hop_x", "redirectTo": "imdb:tt9999002"})
        # sk_deleted has NO redirect doc (removed) while sk_deleted != dc_deleted_redir.
        repo._catalog_redirect_doc(db, sk_cycle).set({"fromCanonicalId": sk_cycle, "redirectTo": "moviebox:p14_cyc_y"})
        repo._catalog_redirect_doc(db, "moviebox:p14_cyc_y").set({"fromCanonicalId": "moviebox:p14_cyc_y", "redirectTo": sk_cycle})
        repo._catalog_redirect_doc(db, sk_valid_multi).set({"fromCanonicalId": sk_valid_multi, "redirectTo": "moviebox:p14_vhop_1"})
        repo._catalog_redirect_doc(db, "moviebox:p14_vhop_1").set({"fromCanonicalId": "moviebox:p14_vhop_1", "redirectTo": dc_valid_multihop})
        # 17-hop chain (> max_hops=16) ending at dc_over_hops.
        for i in range(16):
            repo._catalog_redirect_doc(db, f"moviebox:p14_h{i}").set({
                "fromCanonicalId": f"moviebox:p14_h{i}",
                "redirectTo": f"moviebox:p14_h{i + 1}",
            })
        repo._catalog_redirect_doc(db, "moviebox:p14_h16").set({
            "fromCanonicalId": "moviebox:p14_h16",
            "redirectTo": dc_over_hops,
        })
        repo._catalog_redirect_doc(db, dc_self_redir).set({"fromCanonicalId": dc_self_redir, "redirectTo": "imdb:tt9999003"})

        _pg, psgs = repo._read_catalog_publish_state(db)
        all_keys = list(targets_by_src.keys())
        del_n, del_tgts = repo._rollback_orphaned_migration_docs(
            db,
            None,
            supports_tx,
            src_sid,
            targets_by_src,
            all_keys,
            psgs.get(src_sid, 0),
            changed_src_keys=all_keys,
            rollback_redirected=True,
        )
        assert del_n == 6
        assert del_tgts == {
            (dest_sid, dc_direct_redir),
            (dest_sid, dc_multihop_redir),
            (dest_sid, dc_deleted_redir),
            (dest_sid, dc_cycle_redir),
            (dest_sid, dc_over_hops),
            (src_sid, dc_self_redir),
        }
        assert repo._catalog_record_doc(db, dest_sid, dc_valid_multihop).get().exists is True
        assert repo._catalog_record_doc(db, src_sid, dc_self_clean).get().exists is True

    # Full migration final create exhaustion with alias A -> B redirected to C deletes obsolete B.
    db_e = SqliteFirestoreClient(":memory:")
    repo_e = EiV3Repository(prefix="pass14_sk_exhaust", db_override=db_e)
    alias_a = "moviebox:p14_ex_alias"
    target_b = "imdb:tt9992001"
    target_c = "imdb:tt9992999"
    src_e = _shard_id_for_media_key(alias_a)
    dest_e = _shard_id_for_media_key(target_b)
    if src_e == dest_e:
        for n in range(9992002, 9993000):
            cand = f"imdb:tt{n}"
            if _shard_id_for_media_key(cand) != src_e:
                target_b = cand
                dest_e = _shard_id_for_media_key(cand)
                break
    # Pick 51 extra records in src_e so chunk 2 triggers redirect_aborted after chunk 1 wrote alias A -> B.
    extras_e: List[str] = []
    n_e = 9993100
    while len(extras_e) < 51:
        cand = f"imdb:tt{n_e}"
        n_e += 1
        if _shard_id_for_media_key(cand) == src_e:
            extras_e.append(cand)
    recs_e = {
        c: CatalogRecordV3(canonicalId=c, mediaKey=f"moviebox:p14_e_{i}", title=f"Extra {i}", available=True).model_dump(mode="json")
        for i, c in enumerate(extras_e)
    }
    recs_e[alias_a] = CatalogRecordV3(canonicalId=target_b, mediaKey="moviebox:p14_ex_mk", title="Alias B", available=True).model_dump(mode="json")
    repo_e._catalog_redirect_doc(db_e, alias_a).set({"fromCanonicalId": alias_a, "redirectTo": target_b, "canonicalId": target_b})
    repo_e._catalog_col(db_e).document(src_e).set({
        "shardId": src_e,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": len(recs_e),
        "canonicalIds": list(recs_e.keys()),
        "records": recs_e,
    })

    orig_tx_e = repo_e._run_db_tx
    calls_e = {"n": 0, "g": 0}

    def _abort_e(db_, fb_fs, fn):
        if getattr(fn, "__name__", "") == "_tx_create_if_absent":
            calls_e["n"] += 1
            if calls_e["n"] % 2 == 0:
                if calls_e["n"] == 10:
                    repo_e._catalog_redirect_doc(db_, alias_a).set({
                        "fromCanonicalId": alias_a,
                        "redirectTo": target_c,
                        "canonicalId": target_c,
                    })
                calls_e["g"] += 1
                repo_e._catalog_redirect_meta_doc(db_).set({"redirectGeneration": calls_e["g"]})
        return orig_tx_e(db_, fb_fs, fn)

    monkeypatch.setattr(repo_e, "_run_db_tx", _abort_e)
    res_e = repo_e.migrate_legacy_catalog_shards()
    assert src_e in res_e["unresolvedShards"]
    assert repo_e._catalog_record_doc(db_e, dest_e, target_b).get().exists is False


def test_pass14_retry_reconciles_tracked_targets_against_live_redirects_before_finalize(monkeypatch):
    """Pass 14 Finding 2: Attempt 1 reconciles tracked target B against live redirects BEFORE finalizing."""
    from ei.v3_repository import _shard_id_for_media_key

    alias_a = "moviebox:p14_retry_alias"
    src_sid = _shard_id_for_media_key(alias_a)
    target_b = ""
    target_c = "imdb:tt9994999"
    keep_cid = ""
    for n in range(9994000, 9994900):
        cand = f"imdb:tt{n}"
        s = _shard_id_for_media_key(cand)
        if not target_b and s != src_sid:
            target_b = cand
        elif not keep_cid and s == src_sid:
            keep_cid = cand
        if target_b and keep_cid:
            break
    assert target_b and keep_cid
    dest_sid = _shard_id_for_media_key(target_b)

    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="pass14_retry_redir", db_override=db)

    rec_b = CatalogRecordV3(canonicalId=target_b, mediaKey="moviebox:p14_retry_mk_b", title="Obsolete B", available=True)
    rec_keep = CatalogRecordV3(canonicalId=keep_cid, mediaKey="moviebox:p14_retry_mk_k", title="Keep Rec", available=True)
    repo._catalog_redirect_doc(db, alias_a).set({
        "fromCanonicalId": alias_a,
        "redirectTo": target_b,
        "canonicalId": target_b,
    })
    repo._catalog_col(db).document(src_sid).set({
        "shardId": src_sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 2,
        "canonicalIds": [alias_a, keep_cid],
        "records": {
            alias_a: rec_b.model_dump(mode="json"),
            keep_cid: rec_keep.model_dump(mode="json"),
        },
    })

    orig_tx = repo._run_db_tx
    inj = {"done": False}

    def _redirect_before_first_manifest(db_, fb_fs, fn):
        if not inj["done"] and getattr(fn, "__name__", "") == "_tx_update_manifest":
            inj["done"] = True
            # Attempt 0 already created durable target_b in dest_sid.
            assert repo._catalog_record_doc(db_, dest_sid, target_b).get().exists is True
            # Redirect alias_a -> target_c and bump redirectGeneration to force Attempt 1.
            repo._catalog_redirect_doc(db_, alias_a).set({
                "fromCanonicalId": alias_a,
                "redirectTo": target_c,
                "canonicalId": target_c,
            })
            repo._catalog_redirect_meta_doc(db_).set({"redirectGeneration": 1})
        return orig_tx(db_, fb_fs, fn)

    monkeypatch.setattr(repo, "_run_db_tx", _redirect_before_first_manifest)
    res = repo.migrate_legacy_catalog_shards()
    assert res["migratedShards"] == 1
    assert res["unresolvedShards"] == []
    assert repo._catalog_record_doc(db, dest_sid, target_b).get().exists is False
    assert repo._catalog_record_doc(db, src_sid, keep_cid).get().exists is True

    src_manifest = repo._catalog_col(db).document(src_sid).get().to_dict()
    dest_manifest = repo._catalog_col(db).document(dest_sid).get().to_dict()
    assert src_manifest["migratedToPerRecordDocs"] is True
    assert keep_cid in src_manifest["canonicalIds"]
    assert target_b not in src_manifest["canonicalIds"]
    assert target_b not in dest_manifest["canonicalIds"]

    loaded, _ = repo._load_durable_catalog_shards_from_db(db)
    assert keep_cid in loaded[src_sid].records
    assert target_b not in loaded[dest_sid].records


def test_pass14_pending_dest_manifest_shards_persisted_and_repaired_on_rerun(monkeypatch):
    """Pass 14 Finding 3: Failed dest-only manifest rebuild persists in pendingDestManifestShards and repairs on rerun."""
    from ei.v3_repository import _shard_id_for_media_key

    alias = "moviebox:p14_pdest_alias"
    src_sid = _shard_id_for_media_key(alias)
    target = ""
    for n in range(9995000, 9995900):
        cand = f"imdb:tt{n}"
        if _shard_id_for_media_key(cand) != src_sid:
            target = cand
            break
    assert target
    dest_sid = _shard_id_for_media_key(target)

    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="pass14_pending_dest", db_override=db)

    rec_rescued = CatalogRecordV3(
        canonicalId=target,
        mediaKey="moviebox:p14_pdest_mk",
        title="Rescued Pending Dest",
        available=True,
    )
    repo._catalog_redirect_doc(db, alias).set({"fromCanonicalId": alias, "redirectTo": target, "canonicalId": target})
    repo._catalog_col(db).document(src_sid).set({
        "shardId": src_sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 1,
        "canonicalIds": [alias],
        "records": {alias: rec_rescued.model_dump(mode="json")},
    })
    repo._catalog_col(db).document("serving_pool").set({"records": [], "publishGeneration": 0})

    orig_tx = repo._run_db_tx
    fail_dest = {"active": True}

    def _conflict_dest_manifest(db_, fb_fs, fn):
        if fail_dest["active"] and getattr(fn, "__name__", "") == "_tx_update_dest_manifest":
            pm_ref = repo._global_meta_doc(db_, "catalog_publish_state")
            pm = pm_ref.get().to_dict() or {"generation": 0, "shardGenerations": {}}
            sgs = dict(pm.get("shardGenerations") or {})
            sgs[dest_sid] = int(sgs.get(dest_sid) or 0) + 1
            pm_ref.set({
                "generation": int(pm.get("generation") or 0) + 1,
                "shardGenerations": sgs,
                "servingPoolRebuildNeeded": bool(pm.get("servingPoolRebuildNeeded")),
                "pendingDestManifestShards": list(pm.get("pendingDestManifestShards") or []),
            })
        return orig_tx(db_, fb_fs, fn)

    monkeypatch.setattr(repo, "_run_db_tx", _conflict_dest_manifest)

    r1 = repo.migrate_legacy_catalog_shards()
    assert r1["migratedShards"] == 1
    assert dest_sid in r1["unresolvedShards"]
    assert r1["hasMore"] is True
    assert r1["retryable"] is True

    pm1 = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert dest_sid in (pm1.get("pendingDestManifestShards") or [])
    assert pm1.get("servingPoolRebuildNeeded") is True

    # Concurrent _bump_catalog_publish_generation preserves both pending flags.
    repo._bump_catalog_publish_generation(db, None, {src_sid})
    pm_after_bump = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert dest_sid in (pm_after_bump.get("pendingDestManifestShards") or [])
    assert pm_after_bump.get("servingPoolRebuildNeeded") is True

    # Second run with start_after_shard="shard_07" (0 source shards examined) repairs dest_sid and serving_pool.
    fail_dest["active"] = False
    r2 = repo.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert r2["migratedShards"] == 0
    assert r2["unresolvedShards"] == []
    assert r2["servingPoolUpdated"] is True
    assert r2["hasMore"] is False
    assert r2["retryable"] is False

    pm2 = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert (pm2.get("pendingDestManifestShards") or []) == []
    assert pm2.get("servingPoolRebuildNeeded") is False

    dest_manifest = repo._catalog_col(db).document(dest_sid).get().to_dict()
    assert target in dest_manifest["canonicalIds"]
    pool_after = repo._catalog_col(db).document("serving_pool").get().to_dict()
    assert target in {r["canonicalId"] for r in pool_after["records"]}


# ---------------------------------------------------------------------------
# Pass 15 Review Fixes (PR #16) Regression Tests
# ---------------------------------------------------------------------------


def test_pass15_global_publish_gen_mismatch_retries_dest_and_source_manifests(monkeypatch):
    """Pass 15 Finding 1: Both dest-only and source manifest rebuilds (tx & non-tx) retry on global generation bump, and _tx_ensure_pending_dest bumps generation."""
    from ei.v3_repository import _shard_id_for_media_key

    class _NoTxDbWrapper:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name in ("transaction", "sql_transaction"):
                raise AttributeError(name)
            return getattr(self._inner, name)

    def _pick_cid_for(target_sid: str, start: int) -> str:
        for n in range(start, start + 1000):
            cand = f"imdb:tt{n}"
            if _shard_id_for_media_key(cand) == target_sid:
                return cand
        raise AssertionError(f"Could not find cid for {target_sid}")

    # (A) Destination-only manifest rebuild (tx & non-tx): concurrent migration bumps global
    # generation and adds a new cross-shard record + keeps tsid in pendingDestManifestShards,
    # while leaving shardGenerations[tsid] unchanged. Stale stream MUST retry and include new record.
    for supports_tx in (True, False):
        db = SqliteFirestoreClient(":memory:")
        repo = EiV3Repository(prefix=f"pass15_dest_ggen_{int(supports_tx)}", db_override=db)
        tsid = "shard_05"
        other_src = "shard_01"
        rec_existing = _pick_cid_for(tsid, 9981000)
        rec_concurrent = _pick_cid_for(tsid, 9981100)

        repo._catalog_record_doc(db, tsid, rec_existing).set(
            CatalogRecordV3(
                canonicalId=rec_existing,
                mediaKey="moviebox:p15_dg_1",
                title="Existing",
                available=True,
            ).model_dump(mode="json")
        )
        repo._catalog_col(db).document(tsid).set({
            "shardId": tsid,
            "schemaVersion": 3,
            "version": 1,
            "migratedToPerRecordDocs": True,
            "publishGeneration": 1,
            "recordCount": 0,
            "canonicalIds": [],
            "records": {},
        })
        repo._global_meta_doc(db, "catalog_publish_state").set({
            "generation": 10,
            "shardGenerations": {tsid: 1},
            "servingPoolRebuildNeeded": True,
            "pendingDestManifestShards": [tsid],
        })

        orig_tx = repo._run_db_tx
        inj = {"done": False, "saw_mismatch": False}

        def _inject_concurrent_dest_bump(db_, *args, **kwargs):
            # In tx mode we inject inside _run_db_tx for _tx_update_dest_manifest.
            fn = args[1] if len(args) >= 2 else None
            if not inj["done"] and getattr(fn, "__name__", "") == "_tx_update_dest_manifest":
                inj["done"] = True
                # Write concurrent durable record in tsid and finalize other_src:
                # bumps global generation (10 -> 11) and shardGenerations[other_src],
                # while keeping shardGenerations[tsid] == 1 unchanged!
                repo._catalog_record_doc(db, tsid, rec_concurrent).set(
                    CatalogRecordV3(
                        canonicalId=rec_concurrent,
                        mediaKey="moviebox:p15_dg_2",
                        title="Concurrent Cross-Shard",
                        available=True,
                    ).model_dump(mode="json")
                )
                repo._global_meta_doc(db, "catalog_publish_state").set({
                    "generation": 11,
                    "shardGenerations": {tsid: 1, other_src: 1},
                    "servingPoolRebuildNeeded": True,
                    "pendingDestManifestShards": [tsid],
                })
            res_tx = orig_tx(db_, *args, **kwargs)
            if getattr(fn, "__name__", "") == "_tx_update_dest_manifest" and res_tx[0] == "publish_gen_mismatch":
                inj["saw_mismatch"] = True
            return res_tx

        if supports_tx:
            monkeypatch.setattr(repo, "_run_db_tx", _inject_concurrent_dest_bump)
        else:
            monkeypatch.setattr(repo, "_require_db", lambda _db=db: _NoTxDbWrapper(_db))
            orig_read_ps = repo._read_catalog_publish_state
            ps_calls = {"n": 0}

            def _inject_nontx_dest_bump(db_, _orig=orig_read_ps, _inj=inj, _c=ps_calls):
                out = _orig(db_)
                _c["n"] += 1
                # Call 1 is dest attempt 0 capturing start_global_pub_gen (10).
                # Inject concurrent write + global gen bump (10 -> 11) AFTER capture so
                # dest attempt 0 MUST see publish_gen_mismatch and retry on call 2.
                if not _inj["done"] and _c["n"] == 1:
                    _inj["done"] = True
                    repo._catalog_record_doc(db, tsid, rec_concurrent).set(
                        CatalogRecordV3(
                            canonicalId=rec_concurrent,
                            mediaKey="moviebox:p15_dg_2",
                            title="Concurrent Cross-Shard",
                            available=True,
                        ).model_dump(mode="json")
                    )
                    repo._global_meta_doc(db, "catalog_publish_state").set({
                        "generation": 11,
                        "shardGenerations": {tsid: 1, other_src: 1},
                        "servingPoolRebuildNeeded": True,
                        "pendingDestManifestShards": [tsid],
                    })
                elif _c["n"] >= 2:
                    _inj["saw_mismatch"] = True
                return out

            monkeypatch.setattr(repo, "_read_catalog_publish_state", _inject_nontx_dest_bump)

        res = repo.migrate_legacy_catalog_shards(start_after_shard="shard_07")
        assert inj["done"] is True
        assert inj["saw_mismatch"] is True
        assert res["unresolvedShards"] == []
        assert res["hasMore"] is False

        dest_manifest = repo._catalog_col(db).document(tsid).get().to_dict()
        assert rec_existing in dest_manifest["canonicalIds"]
        assert rec_concurrent in dest_manifest["canonicalIds"]
        pm_after = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
        assert (pm_after.get("pendingDestManifestShards") or []) == []
        assert int(pm_after["generation"]) >= 12

    # (B) Source manifest rebuild (tx & non-tx): global generation bump with unchanged
    # shardGenerations[src_sid] MUST trigger publish_gen_mismatch and retry cleanly.
    for supports_tx in (True, False):
        db_s = SqliteFirestoreClient(":memory:")
        repo_s = EiV3Repository(prefix=f"pass15_src_ggen_{int(supports_tx)}", db_override=db_s)
        src_sid = "shard_02"
        other_sid = "shard_06"
        src_cid = _pick_cid_for(src_sid, 9982000)

        repo_s._catalog_col(db_s).document(src_sid).set({
            "shardId": src_sid,
            "schemaVersion": 3,
            "version": 1,
            "migratedToPerRecordDocs": False,
            "publishGeneration": 2,
            "recordCount": 1,
            "canonicalIds": [src_cid],
            "records": {
                src_cid: CatalogRecordV3(
                    canonicalId=src_cid,
                    mediaKey="moviebox:p15_sg_1",
                    title="Src Record",
                    available=True,
                ).model_dump(mode="json")
            },
        })
        repo_s._global_meta_doc(db_s, "catalog_publish_state").set({
            "generation": 20,
            "shardGenerations": {src_sid: 2},
            "servingPoolRebuildNeeded": False,
            "pendingDestManifestShards": [],
        })

        inj_s = {"done": False, "saw_mismatch": False}
        if supports_tx:
            orig_tx_s = repo_s._run_db_tx

            def _inject_src_ggen(db_, fb_fs, fn):
                if not inj_s["done"] and getattr(fn, "__name__", "") == "_tx_update_manifest":
                    inj_s["done"] = True
                    # Bump ONLY global generation + unrelated shard; leave src_sid at 2!
                    repo_s._global_meta_doc(db_s, "catalog_publish_state").set({
                        "generation": 21,
                        "shardGenerations": {src_sid: 2, other_sid: 1},
                        "servingPoolRebuildNeeded": True,
                        "pendingDestManifestShards": [other_sid],
                    })
                out_tx = orig_tx_s(db_, fb_fs, fn)
                if getattr(fn, "__name__", "") == "_tx_update_manifest" and out_tx[0] == "publish_gen_mismatch":
                    inj_s["saw_mismatch"] = True
                return out_tx

            monkeypatch.setattr(repo_s, "_run_db_tx", _inject_src_ggen)
        else:
            monkeypatch.setattr(repo_s, "_require_db", lambda _db=db_s: _NoTxDbWrapper(_db))
            orig_read_ps_s = repo_s._read_catalog_publish_state
            src_ps_calls = {"n": 0}

            def _inject_nontx_src_ggen(db_, _orig=orig_read_ps_s, _inj=inj_s, _c=src_ps_calls):
                out = _orig(db_)
                _c["n"] += 1
                # Call 1 is src_sid attempt 0 capturing start_global_pub_gen (20).
                # Bump ONLY global generation + unrelated shard AFTER capture so attempt 0
                # MUST detect publish_gen_mismatch and retry on call 2.
                if not _inj["done"] and _c["n"] == 1:
                    _inj["done"] = True
                    repo_s._global_meta_doc(db_s, "catalog_publish_state").set({
                        "generation": 21,
                        "shardGenerations": {src_sid: 2, other_sid: 1},
                        "servingPoolRebuildNeeded": True,
                        "pendingDestManifestShards": [other_sid],
                    })
                elif _c["n"] >= 2:
                    _inj["saw_mismatch"] = True
                return out

            monkeypatch.setattr(repo_s, "_read_catalog_publish_state", _inject_nontx_src_ggen)

        res_s = repo_s.migrate_legacy_catalog_shards(max_shards=1)
        assert inj_s["done"] is True
        assert inj_s["saw_mismatch"] is True
        assert res_s["migratedShards"] == 1
        assert src_sid not in res_s["unresolvedShards"]
        pm_s = repo_s._global_meta_doc(db_s, "catalog_publish_state").get().to_dict()
        assert int(pm_s["generation"]) >= 22

    # (C) _tx_ensure_pending_dest (tx & non-tx) bumps global generation when adding tsid.
    for supports_tx in (True, False):
        db_p = SqliteFirestoreClient(":memory:")
        repo_p = EiV3Repository(prefix=f"pass15_ensure_pdest_{int(supports_tx)}", db_override=db_p)
        tsid_p = "shard_04"
        rec_p = _pick_cid_for(tsid_p, 9983000)
        alias_p = "moviebox:p15_ep_alias"
        src_p = _shard_id_for_media_key(alias_p)
        if src_p == tsid_p:
            alias_p = "moviebox:p15_ep_alias_alt"
            src_p = _shard_id_for_media_key(alias_p)
        assert src_p != tsid_p

        repo_p._catalog_redirect_doc(db_p, alias_p).set({
            "fromCanonicalId": alias_p,
            "redirectTo": rec_p,
            "canonicalId": rec_p,
        })
        repo_p._catalog_col(db_p).document(src_p).set({
            "shardId": src_p,
            "schemaVersion": 3,
            "version": 1,
            "migratedToPerRecordDocs": False,
            "recordCount": 1,
            "canonicalIds": [alias_p],
            "records": {
                alias_p: CatalogRecordV3(
                    canonicalId=rec_p,
                    mediaKey="moviebox:p15_ep_mk",
                    title="Ensure Pending",
                    available=True,
                ).model_dump(mode="json")
            },
        })
        gen_before_ensure = {"val": None}

        if supports_tx:
            orig_tx_p = repo_p._run_db_tx

            def _force_dest_fail_tx(db_, fb_fs, fn):
                if getattr(fn, "__name__", "") == "_tx_update_dest_manifest":
                    pm_ref = repo_p._global_meta_doc(db_p, "catalog_publish_state")
                    pm = pm_ref.get().to_dict() or {"generation": 0, "shardGenerations": {}}
                    # Simulate a state where tsid_p is NOT in pendingDestManifestShards right before
                    # _tx_ensure_pending_dest runs (so adding it must bump global generation!).
                    pm_ref.set({
                        "generation": int(pm.get("generation") or 0) + 1,
                        "shardGenerations": dict(pm.get("shardGenerations") or {}),
                        "servingPoolRebuildNeeded": True,
                        "pendingDestManifestShards": [],
                    })
                    gen_before_ensure["val"] = int(pm.get("generation") or 0) + 1
                return orig_tx_p(db_, fb_fs, fn)

            monkeypatch.setattr(repo_p, "_run_db_tx", _force_dest_fail_tx)
        else:
            monkeypatch.setattr(repo_p, "_require_db", lambda _db=db_p: _NoTxDbWrapper(_db))
            orig_read_ps_p = repo_p._read_catalog_publish_state
            ps_calls_p = {"n": 0}

            def _force_dest_fail_ntx(db_, _orig=orig_read_ps_p, _c=ps_calls_p, _gb=gen_before_ensure):
                out = _orig(db_)
                _c["n"] += 1
                # Call 1 is src_p manifest start; calls 2..4 are the 3 dest manifest attempts.
                # Bump global generation and clear pendingDestManifestShards after capturing
                # dest_start_global_pub_gen so each attempt hits publish_gen_mismatch and then
                # the ensure_pending fallback adds tsid_p back and bumps generation by +1.
                if _c["n"] in (2, 3, 4):
                    pm_ref = repo_p._global_meta_doc(db_p, "catalog_publish_state")
                    pm = pm_ref.get().to_dict() or {"generation": 0, "shardGenerations": {}}
                    new_g = int(pm.get("generation") or 0) + 1
                    pm_ref.set({
                        "generation": new_g,
                        "shardGenerations": dict(pm.get("shardGenerations") or {}),
                        "servingPoolRebuildNeeded": True,
                        "pendingDestManifestShards": [],
                    })
                    _gb["val"] = new_g
                return out

            monkeypatch.setattr(repo_p, "_read_catalog_publish_state", _force_dest_fail_ntx)

        res_p = repo_p.migrate_legacy_catalog_shards()
        assert tsid_p in res_p["unresolvedShards"]
        pm_p_after = repo_p._global_meta_doc(db_p, "catalog_publish_state").get().to_dict()
        assert tsid_p in (pm_p_after.get("pendingDestManifestShards") or [])
        assert gen_before_ensure["val"] is not None
        assert int(pm_p_after["generation"]) == gen_before_ensure["val"] + 1


def test_pass15_migration_journal_recovers_and_rolls_back_after_restart(monkeypatch):
    """Pass 15 Finding 2: Durable per-source-shard migration journal enables crash/restart rollback of obsolete targets and is deleted on finalize."""
    from ei.v3_repository import _shard_id_for_media_key

    alias_a = "moviebox:p15_journal_alias"
    src_sid = _shard_id_for_media_key(alias_a)
    target_b = ""
    target_c = "imdb:tt9984999"
    keep_cid = ""
    for n in range(9984000, 9984900):
        cand = f"imdb:tt{n}"
        s = _shard_id_for_media_key(cand)
        if not target_b and s != src_sid:
            target_b = cand
        elif not keep_cid and s == src_sid:
            keep_cid = cand
        if target_b and keep_cid:
            break
    assert target_b and keep_cid
    dest_sid = _shard_id_for_media_key(target_b)

    # (A) Transactional path: crash right after _tx_create_if_absent commits target B + journal.
    db = SqliteFirestoreClient(":memory:")
    repo1 = EiV3Repository(prefix="pass15_journal_tx", db_override=db)
    rec_b = CatalogRecordV3(canonicalId=target_b, mediaKey="moviebox:p15_j_mk_b", title="Obsolete B", available=True)
    rec_keep = CatalogRecordV3(canonicalId=keep_cid, mediaKey="moviebox:p15_j_mk_k", title="Keep Local", available=True)

    repo1._catalog_redirect_doc(db, alias_a).set({
        "fromCanonicalId": alias_a,
        "redirectTo": target_b,
        "canonicalId": target_b,
    })
    repo1._catalog_col(db).document(src_sid).set({
        "shardId": src_sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 2,
        "canonicalIds": [alias_a, keep_cid],
        "records": {
            alias_a: rec_b.model_dump(mode="json"),
            keep_cid: rec_keep.model_dump(mode="json"),
        },
    })
    # Pre-seed dest_sid manifest with stale reference to target_b so we verify rebuild cleans it too.
    repo1._catalog_col(db).document(dest_sid).set({
        "shardId": dest_sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": True,
        "recordCount": 1,
        "canonicalIds": [target_b],
        "records": {},
    })

    orig_tx1 = repo1._run_db_tx

    def _crash_before_finalize(db_, fb_fs, fn):
        if getattr(fn, "__name__", "") == "_tx_update_manifest":
            raise RuntimeError("simulated crash before finalize")
        return orig_tx1(db_, fb_fs, fn)

    monkeypatch.setattr(repo1, "_run_db_tx", _crash_before_finalize)
    with pytest.raises(RuntimeError, match="simulated crash before finalize"):
        repo1.migrate_legacy_catalog_shards()

    # Durable target B AND journal doc exist after crash.
    assert repo1._catalog_record_doc(db, dest_sid, target_b).get().exists is True
    j_ref = repo1._global_meta_doc(db, f"catalog_migration_journal_{src_sid}")
    j_snap = j_ref.get()
    assert j_snap.exists is True
    j_data = j_snap.to_dict()
    assert [dest_sid, target_b] in j_data["targetsBySrcKey"][alias_a]

    # Redirect changes to A -> C before restart.
    repo1._catalog_redirect_doc(db, alias_a).set({
        "fromCanonicalId": alias_a,
        "redirectTo": target_c,
        "canonicalId": target_c,
    })

    # Fresh EiV3Repository instance (empty in-memory state!) recovers from journal.
    repo2 = EiV3Repository(prefix="pass15_journal_tx", db_override=db)
    res2 = repo2.migrate_legacy_catalog_shards()
    assert res2["migratedShards"] == 1
    assert res2["unresolvedShards"] == []
    # Obsolete B rolled back and removed from dest_sid manifest.
    assert repo2._catalog_record_doc(db, dest_sid, target_b).get().exists is False
    dest_after = repo2._catalog_col(db).document(dest_sid).get().to_dict()
    assert target_b not in dest_after["canonicalIds"]
    # Valid local record preserved and journal deleted on clean finalization.
    assert repo2._catalog_record_doc(db, src_sid, keep_cid).get().exists is True
    assert repo2._global_meta_doc(db, f"catalog_migration_journal_{src_sid}").get().exists is False

    # (B) Non-tx path: write-ahead journal written strictly BEFORE _batch_set, and deleted on finalize.
    class _NoTxDbWrapper:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name in ("transaction", "sql_transaction"):
                raise AttributeError(name)
            return getattr(self._inner, name)

    db_n = SqliteFirestoreClient(":memory:")
    repo_n1 = EiV3Repository(prefix="pass15_journal_ntx", db_override=db_n)
    repo_n1._catalog_redirect_doc(db_n, alias_a).set({
        "fromCanonicalId": alias_a,
        "redirectTo": target_b,
        "canonicalId": target_b,
    })
    repo_n1._catalog_col(db_n).document(src_sid).set({
        "shardId": src_sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "recordCount": 2,
        "canonicalIds": [alias_a, keep_cid],
        "records": {
            alias_a: rec_b.model_dump(mode="json"),
            keep_cid: rec_keep.model_dump(mode="json"),
        },
    })
    monkeypatch.setattr(repo_n1, "_require_db", lambda _db=db_n: _NoTxDbWrapper(_db))
    orig_bset = repo_n1._batch_set
    journal_existed_before_bset = {"ok": False}

    def _fail_after_writing_b(db_, writes):
        j_doc_now = repo_n1._global_meta_doc(db_n, f"catalog_migration_journal_{src_sid}").get()
        journal_existed_before_bset["ok"] = bool(j_doc_now.exists)
        # Write first record then simulate mid-batch crash.
        if writes:
            orig_bset(db_, writes[:1])
        raise RuntimeError("simulated mid-batch crash")

    monkeypatch.setattr(repo_n1, "_batch_set", _fail_after_writing_b)
    with pytest.raises(RuntimeError, match="simulated mid-batch crash"):
        repo_n1.migrate_legacy_catalog_shards()

    assert journal_existed_before_bset["ok"] is True
    assert repo_n1._global_meta_doc(db_n, f"catalog_migration_journal_{src_sid}").get().exists is True

    # Redirect changes before non-tx restart.
    repo_n1._catalog_redirect_doc(db_n, alias_a).set({
        "fromCanonicalId": alias_a,
        "redirectTo": target_c,
        "canonicalId": target_c,
    })
    repo_n2 = EiV3Repository(prefix="pass15_journal_ntx", db_override=db_n)
    monkeypatch.setattr(repo_n2, "_require_db", lambda _db=db_n: _NoTxDbWrapper(_db))
    res_n2 = repo_n2.migrate_legacy_catalog_shards()
    assert res_n2["migratedShards"] == 1
    assert repo_n2._catalog_record_doc(db_n, dest_sid, target_b).get().exists is False
    assert repo_n2._catalog_record_doc(db_n, src_sid, keep_cid).get().exists is True
    assert repo_n2._global_meta_doc(db_n, f"catalog_migration_journal_{src_sid}").get().exists is False


def test_pass15_nontx_dest_and_serving_pool_crash_safe_ordering(monkeypatch):
    """Pass 15 Finding 3: Non-tx dest & serving_pool repairs write data FIRST and only clear pending flags after success."""
    from ei.v3_repository import _shard_id_for_media_key

    tsid = "shard_05"
    target = ""
    for n in range(9985000, 9985900):
        cand = f"imdb:tt{n}"
        if _shard_id_for_media_key(cand) == tsid:
            target = cand
            break
    assert target

    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="pass15_nontx_order", db_override=db)
    repo._catalog_record_doc(db, tsid, target).set(
        CatalogRecordV3(
            canonicalId=target,
            mediaKey="moviebox:p15_ord_mk",
            title="Order Check Record",
            available=True,
        ).model_dump(mode="json")
    )
    repo._catalog_col(db).document(tsid).set({
        "shardId": tsid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": True,
        "publishGeneration": 1,
        "recordCount": 0,
        "canonicalIds": [],
        "records": {},
    })
    repo._catalog_col(db).document("serving_pool").set({"records": [], "publishGeneration": 0})
    repo._global_meta_doc(db, "catalog_publish_state").set({
        "generation": 5,
        "shardGenerations": {tsid: 1},
        "servingPoolRebuildNeeded": True,
        "pendingDestManifestShards": [tsid],
    })

    write_log: List[str] = []
    fail_target = {"doc": tsid}

    class _InterceptDoc:
        def __init__(self, inner, doc_id):
            self._inner = inner
            self._doc_id = doc_id

        def set(self, data, merge=False):
            if fail_target["doc"] == self._doc_id:
                raise RuntimeError(f"boom on {self._doc_id}")
            write_log.append(self._doc_id)
            return self._inner.set(data, merge=merge)

        def delete(self):
            write_log.append(f"del:{self._doc_id}")
            return self._inner.delete()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    class _InterceptCol:
        def __init__(self, inner):
            self._inner = inner

        def document(self, doc_id):
            return _InterceptDoc(self._inner.document(doc_id), doc_id)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    class _NoTxInterceptDb:
        def __init__(self, inner):
            self._inner = inner

        def collection(self, name):
            return _InterceptCol(self._inner.collection(name))

        def __getattr__(self, name):
            if name in ("transaction", "sql_transaction"):
                raise AttributeError(name)
            return getattr(self._inner, name)

    monkeypatch.setattr(repo, "_require_db", lambda: _NoTxInterceptDb(db))

    # 1. dest_ref.set raises -> tsid MUST remain in pendingDestManifestShards!
    with pytest.raises(RuntimeError, match=f"boom on {tsid}"):
        repo.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    pm_after_dest_fail = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert tsid in (pm_after_dest_fail.get("pendingDestManifestShards") or [])
    assert pm_after_dest_fail.get("servingPoolRebuildNeeded") is True
    assert write_log == []

    # 2. dest_ref.set succeeds, pool_ref.set raises -> tsid cleared in dest step,
    #    dest written BEFORE catalog_publish_state, and servingPoolRebuildNeeded stays True!
    fail_target["doc"] = "serving_pool"
    with pytest.raises(RuntimeError, match="boom on serving_pool"):
        repo.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert write_log[:2] == [tsid, "catalog_publish_state"]
    pm_after_pool_fail = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert (pm_after_pool_fail.get("pendingDestManifestShards") or []) == []
    assert pm_after_pool_fail.get("servingPoolRebuildNeeded") is True
    dest_repaired = repo._catalog_col(db).document(tsid).get().to_dict()
    assert target in dest_repaired["canonicalIds"]

    # 3. Rerun repairs serving_pool FIRST and clears servingPoolRebuildNeeded AFTER success.
    write_log.clear()
    fail_target["doc"] = None
    res_ok = repo.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert res_ok["servingPoolUpdated"] is True
    assert res_ok["hasMore"] is False
    assert write_log == ["serving_pool", "catalog_publish_state"]
    pm_done = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert pm_done.get("servingPoolRebuildNeeded") is False
    pool_after = repo._catalog_col(db).document("serving_pool").get().to_dict()
    assert target in {r["canonicalId"] for r in pool_after["records"]}


def test_pass16_nontx_dest_and_source_manifest_crash_recovery(monkeypatch):
    """Pass 16 Finding 1: Crash after dest_ref.set (dest.gen > meta.shardGen) self-heals while mid-stream bump retries."""
    from ei.v3_repository import _shard_id_for_media_key

    def _pick_cid_for(target_sid: str, start: int) -> str:
        for n in range(start, start + 1000):
            cand = f"imdb:tt{n}"
            if _shard_id_for_media_key(cand) == target_sid:
                return cand
        raise AssertionError(f"Could not find cid for {target_sid}")

    class _NoTxDbWrapper:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name in ("transaction", "sql_transaction"):
                raise AttributeError(name)
            return getattr(self._inner, name)

    # (A) Non-tx dest repair crash after dest_ref.set -> rerun self-heals & clears pendingDestManifestShards.
    tsid = "shard_05"
    rec_a = _pick_cid_for(tsid, 9991000)
    rec_b = _pick_cid_for(tsid, 9991500)
    db = SqliteFirestoreClient(":memory:")
    repo1 = EiV3Repository(prefix="pass16_dest_crash", db_override=db)
    repo1._catalog_record_doc(db, tsid, rec_a).set(
        CatalogRecordV3(canonicalId=rec_a, mediaKey="moviebox:p16_d_a", title="Rec A", available=True).model_dump(mode="json")
    )
    repo1._catalog_col(db).document(tsid).set({
        "shardId": tsid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": True,
        "publishGeneration": 1,
        "recordCount": 0,
        "canonicalIds": [],
        "records": {},
    })
    repo1._catalog_col(db).document("serving_pool").set({"records": [], "publishGeneration": 0})
    repo1._global_meta_doc(db, "catalog_publish_state").set({
        "generation": 5,
        "shardGenerations": {tsid: 1},
        "servingPoolRebuildNeeded": True,
        "pendingDestManifestShards": [tsid],
    })

    class _FailMetaAfterDestDoc:
        def __init__(self, inner, doc_id):
            self._inner = inner
            self._doc_id = doc_id

        def set(self, data, merge=False):
            if self._doc_id == "catalog_publish_state":
                raise RuntimeError("crash after dest_ref.set")
            return self._inner.set(data, merge=merge)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    class _FailMetaCol:
        def __init__(self, inner):
            self._inner = inner

        def document(self, doc_id):
            return _FailMetaAfterDestDoc(self._inner.document(doc_id), doc_id)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    class _FailMetaDb:
        def __init__(self, inner):
            self._inner = inner

        def collection(self, name):
            return _FailMetaCol(self._inner.collection(name))

        def __getattr__(self, name):
            if name in ("transaction", "sql_transaction"):
                raise AttributeError(name)
            return getattr(self._inner, name)

    monkeypatch.setattr(repo1, "_require_db", lambda: _FailMetaDb(db))
    with pytest.raises(RuntimeError, match="crash after dest_ref.set"):
        repo1.migrate_legacy_catalog_shards(start_after_shard="shard_07")

    # Crashed state: dest manifest is at publishGeneration=2 while meta.shardGenerations[tsid]=1.
    assert repo1._catalog_col(db).document(tsid).get().to_dict()["publishGeneration"] == 2
    pm_crashed = repo1._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert pm_crashed["shardGenerations"][tsid] == 1
    assert tsid in pm_crashed["pendingDestManifestShards"]

    # Rerun on a fresh non-tx repo self-heals cleanly without looping!
    repo2 = EiV3Repository(prefix="pass16_dest_crash", db_override=db)
    monkeypatch.setattr(repo2, "_require_db", lambda: _NoTxDbWrapper(db))
    res_heal = repo2.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert res_heal["unresolvedShards"] == []
    assert res_heal["hasMore"] is False
    dest_healed = repo2._catalog_col(db).document(tsid).get().to_dict()
    assert rec_a in dest_healed["canonicalIds"]
    assert dest_healed["publishGeneration"] >= 3
    pm_healed = repo2._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert pm_healed["pendingDestManifestShards"] == []
    assert pm_healed["servingPoolRebuildNeeded"] is False
    assert pm_healed["shardGenerations"][tsid] == dest_healed["publishGeneration"]
    assert pm_healed["generation"] >= dest_healed["publishGeneration"]

    # (B) Mid-stream concurrent write bumping dest.publishGeneration STILL triggers retry.
    repo3 = EiV3Repository(prefix="pass16_dest_crash", db_override=db)
    monkeypatch.setattr(repo3, "_require_db", lambda: _NoTxDbWrapper(db))
    cur_dest_gen = int(repo3._catalog_col(db).document(tsid).get().to_dict()["publishGeneration"])
    cur_pm = repo3._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    repo3._global_meta_doc(db, "catalog_publish_state").set({
        "generation": int(cur_pm["generation"]),
        "shardGenerations": {tsid: cur_dest_gen - 1},  # simulate crashed prior write
        "servingPoolRebuildNeeded": True,
        "pendingDestManifestShards": [tsid],
    })
    orig_col_stream = repo3._catalog_records_col
    inj = {"done": False, "attempts": 0}

    class _StreamInjectCol:
        def __init__(self, inner):
            self._inner = inner

        def stream(self):
            res = list(self._inner.stream())
            inj["attempts"] += 1
            if not inj["done"]:
                inj["done"] = True
                # Concurrent writer adds rec_b and bumps dest.publishGeneration ABOVE baseline!
                repo3._catalog_record_doc(db, tsid, rec_b).set(
                    CatalogRecordV3(canonicalId=rec_b, mediaKey="moviebox:p16_d_b", title="Rec B", available=True).model_dump(mode="json")
                )
                d_ref = repo3._catalog_col(db).document(tsid)
                d_data = d_ref.get().to_dict()
                d_data["publishGeneration"] = cur_dest_gen + 1
                d_ref.set(d_data, merge=False)
            return res

        def __getattr__(self, name):
            return getattr(self._inner, name)

    monkeypatch.setattr(
        repo3,
        "_catalog_records_col",
        lambda db_, sid_: _StreamInjectCol(orig_col_stream(db_, sid_)) if sid_ == tsid else orig_col_stream(db_, sid_),
    )
    res_retry = repo3.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert inj["done"] is True
    assert inj["attempts"] >= 2
    assert res_retry["unresolvedShards"] == []
    dest_after_retry = repo3._catalog_col(db).document(tsid).get().to_dict()
    assert rec_a in dest_after_retry["canonicalIds"]
    assert rec_b in dest_after_retry["canonicalIds"]
    assert dest_after_retry["publishGeneration"] >= cur_dest_gen + 2
    pm_after_retry = repo3._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert pm_after_retry["pendingDestManifestShards"] == []
    assert pm_after_retry["generation"] >= dest_after_retry["publishGeneration"]

    # (C) Source manifest with publishGeneration > meta.shardGenerations[src_sid] also self-heals.
    src_sid = "shard_02"
    src_cid = _pick_cid_for(src_sid, 9991800)
    db_s = SqliteFirestoreClient(":memory:")
    repo_s = EiV3Repository(prefix="pass16_src_crash", db_override=db_s)
    repo_s._catalog_col(db_s).document(src_sid).set({
        "shardId": src_sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": False,
        "publishGeneration": 7,
        "recordCount": 1,
        "canonicalIds": [src_cid],
        "records": {
            src_cid: CatalogRecordV3(canonicalId=src_cid, mediaKey="moviebox:p16_s_a", title="Src A", available=True).model_dump(mode="json")
        },
    })
    repo_s._global_meta_doc(db_s, "catalog_publish_state").set({
        "generation": 4,
        "shardGenerations": {src_sid: 3},
        "servingPoolRebuildNeeded": False,
        "pendingDestManifestShards": [],
    })
    monkeypatch.setattr(repo_s, "_require_db", lambda: _NoTxDbWrapper(db_s))
    res_s = repo_s.migrate_legacy_catalog_shards(max_shards=1)
    assert res_s["migratedShards"] == 1
    assert res_s["unresolvedShards"] == []
    src_after = repo_s._catalog_col(db_s).document(src_sid).get().to_dict()
    assert src_after["publishGeneration"] == 8
    pm_s = repo_s._global_meta_doc(db_s, "catalog_publish_state").get().to_dict()
    assert pm_s["shardGenerations"][src_sid] == 8
    assert pm_s["generation"] >= 8


def test_pass16_nontx_serving_pool_crash_recovery(monkeypatch):
    """Pass 16 Finding 2: Crash after pool_ref.set (pool.gen > meta.gen) self-heals and clears servingPoolRebuildNeeded."""
    from ei.v3_repository import _shard_id_for_media_key

    class _NoTxDbWrapper:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name in ("transaction", "sql_transaction"):
                raise AttributeError(name)
            return getattr(self._inner, name)

    cid = "imdb:tt9992001"
    sid = _shard_id_for_media_key(cid)
    db = SqliteFirestoreClient(":memory:")
    repo = EiV3Repository(prefix="pass16_pool_crash", db_override=db)
    repo._catalog_record_doc(db, sid, cid).set(
        CatalogRecordV3(canonicalId=cid, mediaKey="moviebox:p16_pool_1", title="Pool Rec", available=True).model_dump(mode="json")
    )
    repo._catalog_col(db).document(sid).set({
        "shardId": sid,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": True,
        "publishGeneration": 2,
        "recordCount": 1,
        "canonicalIds": [cid],
        "records": {},
    })
    # Simulate crash after pool_ref.set wrote publishGeneration=6 while meta.generation stayed at 5.
    repo._catalog_col(db).document("serving_pool").set({"records": [], "publishGeneration": 6})
    repo._global_meta_doc(db, "catalog_publish_state").set({
        "generation": 5,
        "shardGenerations": {sid: 2},
        "servingPoolRebuildNeeded": True,
        "pendingDestManifestShards": [],
    })
    monkeypatch.setattr(repo, "_require_db", lambda: _NoTxDbWrapper(db))

    res = repo.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert res["servingPoolUpdated"] is True
    assert res["servingPoolRebuildFailed"] is False
    assert res["hasMore"] is False
    pool_after = repo._catalog_col(db).document("serving_pool").get().to_dict()
    pm_after = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert pool_after["publishGeneration"] == 7
    assert pm_after["generation"] == 7
    assert pm_after["servingPoolRebuildNeeded"] is False
    assert cid in {r["canonicalId"] for r in pool_after["records"]}

    # Also verify pool.publishGeneration > meta.generation triggers rebuild even when flag is False.
    repo._catalog_col(db).document("serving_pool").set({"records": [], "publishGeneration": 12})
    repo._global_meta_doc(db, "catalog_publish_state").set({
        "generation": 7,
        "shardGenerations": {sid: 2},
        "servingPoolRebuildNeeded": False,
        "pendingDestManifestShards": [],
    })
    res2 = repo.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert res2["servingPoolUpdated"] is True
    pool_after2 = repo._catalog_col(db).document("serving_pool").get().to_dict()
    pm_after2 = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert pool_after2["publishGeneration"] == 13
    assert pm_after2["generation"] == 13
    assert pm_after2["servingPoolRebuildNeeded"] is False
    assert cid in {r["canonicalId"] for r in pool_after2["records"]}


def test_pass16_rollback_durably_persists_pending_dest_shards(monkeypatch):
    """Pass 16 Finding 3: Rollback crash after deleting cross-shard orphan retains pendingDestManifestShards (tx & non-tx)."""
    from ei.v3_repository import _get_fb_firestore, _shard_id_for_media_key

    alias_a = "moviebox:p16_rb_alias"
    src_sid = _shard_id_for_media_key(alias_a)
    target_b = ""
    for n in range(9993000, 9993900):
        cand = f"imdb:tt{n}"
        if _shard_id_for_media_key(cand) != src_sid:
            target_b = cand
            break
    assert target_b
    dest_sid = _shard_id_for_media_key(target_b)

    class _NoTxDbWrapper:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name in ("transaction", "sql_transaction"):
                raise AttributeError(name)
            return getattr(self._inner, name)

    for supports_tx in (True, False):
        db = SqliteFirestoreClient(":memory:")
        repo1 = EiV3Repository(prefix=f"pass16_rb_pdest_{int(supports_tx)}", db_override=db)
        rec_b = CatalogRecordV3(canonicalId=target_b, mediaKey="moviebox:p16_rb_mk", title="Orphan B", available=True)
        rec_payload = rec_b.model_dump(mode="json")
        src_canon = repo1._canon_json(rec_payload)
        payload_canon = repo1._canon_json(rec_payload)
        rec_payload["_legacyMigrationMeta"] = {
            "sourceShard": src_sid,
            "sourceKey": alias_a,
            "sourceCanon": src_canon,
            "payloadCanon": payload_canon,
        }
        repo1._catalog_record_doc(db, dest_sid, target_b).set(rec_payload)
        repo1._catalog_col(db).document(src_sid).set({
            "shardId": src_sid,
            "schemaVersion": 3,
            "version": 1,
            "migratedToPerRecordDocs": True,
            "publishGeneration": 1,
            "recordCount": 0,
            "canonicalIds": [],
            "records": {},
        })
        repo1._catalog_col(db).document(dest_sid).set({
            "shardId": dest_sid,
            "schemaVersion": 3,
            "version": 1,
            "migratedToPerRecordDocs": True,
            "publishGeneration": 1,
            "recordCount": 1,
            "canonicalIds": [target_b],
            "records": {},
        })
        repo1._catalog_col(db).document("serving_pool").set({
            "records": [rec_b.model_dump(mode="json")],
            "publishGeneration": 1,
        })
        repo1._global_meta_doc(db, "catalog_publish_state").set({
            "generation": 3,
            "shardGenerations": {src_sid: 1, dest_sid: 1},
            "servingPoolRebuildNeeded": False,
            "pendingDestManifestShards": [],
        })

        if not supports_tx:
            monkeypatch.setattr(repo1, "_require_db", lambda _db=db: _NoTxDbWrapper(_db))
            orig_bdel = repo1._batch_delete
            write_ahead_verified = {"ok": False}

            def _crash_after_delete(db_, refs, _orig=orig_bdel, _r=repo1, _d=db, _ds=dest_sid, _v=write_ahead_verified):
                pm_now = _r._global_meta_doc(_d, "catalog_publish_state").get().to_dict()
                _v["ok"] = (
                    _ds in (pm_now.get("pendingDestManifestShards") or [])
                    and pm_now.get("servingPoolRebuildNeeded") is True
                )
                _orig(db_, refs)
                raise RuntimeError("crash after non-tx delete")

            monkeypatch.setattr(repo1, "_batch_delete", _crash_after_delete)
            with pytest.raises(RuntimeError, match="crash after non-tx delete"):
                repo1._rollback_orphaned_migration_docs(
                    db,
                    None,
                    False,
                    src_sid,
                    {alias_a: [(dest_sid, target_b)]},
                    [alias_a],
                    1,
                )
            assert write_ahead_verified["ok"] is True
        else:
            del_n, del_tgts, aborted = repo1._rollback_orphaned_migration_docs_with_status(
                db,
                _get_fb_firestore(),
                True,
                src_sid,
                {alias_a: [(dest_sid, target_b)]},
                [alias_a],
                1,
            )
            assert del_n == 1
            assert del_tgts == {(dest_sid, target_b)}
            assert aborted is False

        # Orphan doc is already deleted, but pendingDestManifestShards & servingPoolRebuildNeeded are durable!
        assert repo1._catalog_record_doc(db, dest_sid, target_b).get().exists is False
        pm_mid = repo1._global_meta_doc(db, "catalog_publish_state").get().to_dict()
        assert dest_sid in pm_mid["pendingDestManifestShards"]
        assert pm_mid["servingPoolRebuildNeeded"] is True
        # Source shard generation preserved so multi-chunk rollbacks don't abort themselves.
        assert pm_mid["shardGenerations"][src_sid] == 1

        # Fresh repository rerun rebuilds stale destination manifest and serving_pool!
        repo2 = EiV3Repository(prefix=f"pass16_rb_pdest_{int(supports_tx)}", db_override=db)
        if not supports_tx:
            monkeypatch.setattr(repo2, "_require_db", lambda _db=db: _NoTxDbWrapper(_db))
        res = repo2.migrate_legacy_catalog_shards(start_after_shard="shard_07")
        assert res["unresolvedShards"] == []
        assert res["hasMore"] is False
        dest_after = repo2._catalog_col(db).document(dest_sid).get().to_dict()
        assert target_b not in dest_after["canonicalIds"]
        pool_after = repo2._catalog_col(db).document("serving_pool").get().to_dict()
        assert target_b not in {r["canonicalId"] for r in pool_after["records"]}
        pm_done = repo2._global_meta_doc(db, "catalog_publish_state").get().to_dict()
        assert pm_done["pendingDestManifestShards"] == []
        assert pm_done["servingPoolRebuildNeeded"] is False


def test_pass16_orphan_journal_recovery_when_manifest_deleted_or_migrated():
    """Pass 16 Finding 4: Orphan journals recover even when source manifest is deleted or empty+migratedToPerRecordDocs=True."""
    from ei.v3_repository import _shard_id_for_media_key

    def _pick_cid_for(target_sid: str, start: int) -> str:
        for n in range(start, start + 1000):
            cand = f"imdb:tt{n}"
            if _shard_id_for_media_key(cand) == target_sid:
                return cand
        raise AssertionError(f"Could not find cid for {target_sid}")

    def _make_mig_doc(repo, src_sid, src_key, cid, mk, title):
        rec = CatalogRecordV3(canonicalId=cid, mediaKey=mk, title=title, available=True)
        payload = rec.model_dump(mode="json")
        canon = repo._canon_json(payload)
        payload["_legacyMigrationMeta"] = {
            "sourceShard": src_sid,
            "sourceKey": src_key,
            "sourceCanon": canon,
            "payloadCanon": canon,
        }
        return payload

    # (A) Deleted source manifest (shard_00) skipped by start_after_shard="shard_07" & max_shards=0.
    db_a = SqliteFirestoreClient(":memory:")
    repo_a = EiV3Repository(prefix="pass16_j_del", db_override=db_a)
    src_a = "shard_00"
    dest_a = "shard_03"
    orphan_same_a = _pick_cid_for(src_a, 9994000)
    orphan_cross_a = _pick_cid_for(dest_a, 9994200)
    auth_cross_a = _pick_cid_for(dest_a, 9994400)

    repo_a._catalog_record_doc(db_a, src_a, orphan_same_a).set(
        _make_mig_doc(repo_a, src_a, orphan_same_a, orphan_same_a, "moviebox:p16_ja_1", "Orphan Same")
    )
    repo_a._catalog_record_doc(db_a, dest_a, orphan_cross_a).set(
        _make_mig_doc(repo_a, src_a, orphan_cross_a, orphan_cross_a, "moviebox:p16_ja_2", "Orphan Cross")
    )
    repo_a._catalog_record_doc(db_a, dest_a, auth_cross_a).set(
        CatalogRecordV3(canonicalId=auth_cross_a, mediaKey="moviebox:p16_ja_3", title="Authoritative", available=True).model_dump(mode="json")
    )
    # dest_a has stale manifest referencing both orphan_cross_a and auth_cross_a; src_a manifest is DELETED.
    repo_a._catalog_col(db_a).document(dest_a).set({
        "shardId": dest_a,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": True,
        "publishGeneration": 1,
        "recordCount": 2,
        "canonicalIds": [orphan_cross_a, auth_cross_a],
        "records": {},
    })
    repo_a._global_meta_doc(db_a, f"catalog_migration_journal_{src_a}").set({
        "targetsBySrcKey": {
            orphan_same_a: [[src_a, orphan_same_a]],
            orphan_cross_a: [[dest_a, orphan_cross_a]],
            auth_cross_a: [[dest_a, auth_cross_a]],
        },
        "updatedAtMs": 1,
    })

    res_a = repo_a.migrate_legacy_catalog_shards(max_shards=0, start_after_shard="shard_07")
    assert res_a["unresolvedShards"] == []
    assert res_a["hasMore"] is False
    assert res_a["retryable"] is False
    assert repo_a._catalog_record_doc(db_a, src_a, orphan_same_a).get().exists is False
    assert repo_a._catalog_record_doc(db_a, dest_a, orphan_cross_a).get().exists is False
    assert repo_a._catalog_record_doc(db_a, dest_a, auth_cross_a).get().exists is True
    # Deleted source manifest stays deleted (not recreated).
    assert repo_a._catalog_col(db_a).document(src_a).get().exists is False
    # Affected dest_a manifest rebuilt without orphan_cross_a, keeping auth_cross_a.
    dest_a_after = repo_a._catalog_col(db_a).document(dest_a).get().to_dict()
    assert orphan_cross_a not in dest_a_after["canonicalIds"]
    assert auth_cross_a in dest_a_after["canonicalIds"]
    # Journal deleted.
    assert repo_a._global_meta_doc(db_a, f"catalog_migration_journal_{src_a}").get().exists is False

    # (B) Empty + migratedToPerRecordDocs=True source manifest (shard_01) skipped by start_after_shard="shard_07".
    db_b = SqliteFirestoreClient(":memory:")
    repo_b = EiV3Repository(prefix="pass16_j_mig", db_override=db_b)
    src_b = "shard_01"
    dest_b = "shard_04"
    orphan_same_b = _pick_cid_for(src_b, 9995000)
    auth_same_b = _pick_cid_for(src_b, 9995200)
    orphan_cross_b = _pick_cid_for(dest_b, 9995400)

    repo_b._catalog_record_doc(db_b, src_b, orphan_same_b).set(
        _make_mig_doc(repo_b, src_b, orphan_same_b, orphan_same_b, "moviebox:p16_jb_1", "Orphan Same B")
    )
    repo_b._catalog_record_doc(db_b, src_b, auth_same_b).set(
        CatalogRecordV3(canonicalId=auth_same_b, mediaKey="moviebox:p16_jb_2", title="Auth Same B", available=True).model_dump(mode="json")
    )
    repo_b._catalog_record_doc(db_b, dest_b, orphan_cross_b).set(
        _make_mig_doc(repo_b, src_b, orphan_cross_b, orphan_cross_b, "moviebox:p16_jb_3", "Orphan Cross B")
    )
    repo_b._catalog_col(db_b).document(src_b).set({
        "shardId": src_b,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": True,
        "publishGeneration": 1,
        "recordCount": 2,
        "canonicalIds": [orphan_same_b, auth_same_b],
        "records": {},
    })
    repo_b._catalog_col(db_b).document(dest_b).set({
        "shardId": dest_b,
        "schemaVersion": 3,
        "version": 1,
        "migratedToPerRecordDocs": True,
        "publishGeneration": 1,
        "recordCount": 1,
        "canonicalIds": [orphan_cross_b],
        "records": {},
    })
    repo_b._global_meta_doc(db_b, f"catalog_migration_journal_{src_b}").set({
        "targetsBySrcKey": {
            orphan_same_b: [[src_b, orphan_same_b]],
            auth_same_b: [[src_b, auth_same_b]],
            orphan_cross_b: [[dest_b, orphan_cross_b]],
        },
        "updatedAtMs": 1,
    })

    res_b = repo_b.migrate_legacy_catalog_shards(max_shards=0, start_after_shard="shard_07")
    assert res_b["unresolvedShards"] == []
    assert res_b["hasMore"] is False
    assert res_b["retryable"] is False
    assert repo_b._catalog_record_doc(db_b, src_b, orphan_same_b).get().exists is False
    assert repo_b._catalog_record_doc(db_b, dest_b, orphan_cross_b).get().exists is False
    assert repo_b._catalog_record_doc(db_b, src_b, auth_same_b).get().exists is True
    # BOTH src_b and dest_b manifests rebuilt!
    src_b_after = repo_b._catalog_col(db_b).document(src_b).get().to_dict()
    assert orphan_same_b not in src_b_after["canonicalIds"]
    assert auth_same_b in src_b_after["canonicalIds"]
    dest_b_after = repo_b._catalog_col(db_b).document(dest_b).get().to_dict()
    assert orphan_cross_b not in dest_b_after["canonicalIds"]
    assert repo_b._global_meta_doc(db_b, f"catalog_migration_journal_{src_b}").get().exists is False


def test_pass17_nontx_finalized_manifest_crash_or_journal_delete_failure_preserves_migrated_records(monkeypatch):
    """Pass 17 Critical: Orphan recovery never deletes records committed by a finalized non-tx manifest."""
    from ei.v3_repository import _shard_id_for_media_key

    class _NoTxDbWrapper:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name in ("transaction", "sql_transaction"):
                raise AttributeError(name)
            return getattr(self._inner, name)

    def _pick_cid_for(target_sid: str, start: int) -> str:
        for n in range(start, start + 1000):
            cand = f"imdb:tt{n}"
            if _shard_id_for_media_key(cand) == target_sid:
                return cand
        raise AssertionError(f"Could not find cid for {target_sid}")

    for mode in ("crash_before_journal_delete", "caught_journal_delete_error"):
        db = SqliteFirestoreClient(":memory:")
        repo1 = EiV3Repository(prefix=f"pass17_j_{mode}", db_override=db)
        src_sid = "shard_02"
        dest_sid = "shard_05"
        same_cid = _pick_cid_for(src_sid, 9996000)
        cross_mk = ""
        for n in range(9996200, 9996900):
            cand = f"moviebox:p17_mk_{n}"
            if _shard_id_for_media_key(cand) == src_sid:
                cross_mk = cand
                break
        assert cross_mk
        cross_cid = _pick_cid_for(dest_sid, 9996500)

        same_rec = CatalogRecordV3(canonicalId=same_cid, mediaKey="moviebox:p17_same", title="Same Migrated", available=True)
        cross_rec = CatalogRecordV3(canonicalId=cross_cid, mediaKey=cross_mk, title="Cross Migrated", available=True)
        repo1._catalog_col(db).document(src_sid).set({
            "shardId": src_sid,
            "schemaVersion": 3,
            "version": 1,
            "migratedToPerRecordDocs": False,
            "records": {
                same_cid: same_rec.model_dump(mode="json"),
                cross_mk: cross_rec.model_dump(mode="json"),
            },
        })

        no_tx = _NoTxDbWrapper(db)
        monkeypatch.setattr(repo1, "_require_db", lambda _ntx=no_tx: _ntx)
        journal_doc_id = f"catalog_migration_journal_{src_sid}"
        orig_global_meta = repo1._global_meta_doc

        class _FailingDeleteJournalRef:
            def __init__(self, inner):
                self._inner = inner

            def delete(self):
                raise RuntimeError("simulated journal delete failure")

            def __getattr__(self, name):
                return getattr(self._inner, name)

        def _patched_global_meta(db_, doc_name, _orig=orig_global_meta, _jid=journal_doc_id, _mode=mode):
            ref = _orig(db_, doc_name)
            if doc_name == _jid:
                return _FailingDeleteJournalRef(ref)
            return ref

        monkeypatch.setattr(repo1, "_global_meta_doc", _patched_global_meta)
        if mode == "crash_before_journal_delete":
            # Simulate hard crash right after manifest_ref.set(final_md) by raising BaseException.
            class _HardCrashJournalRef(_FailingDeleteJournalRef):
                def delete(self):
                    raise BaseException("hard crash before journal delete")

            def _patched_global_meta_crash(db_, doc_name, _orig=orig_global_meta, _jid=journal_doc_id):
                ref = _orig(db_, doc_name)
                if doc_name == _jid:
                    return _HardCrashJournalRef(ref)
                return ref

            monkeypatch.setattr(repo1, "_global_meta_doc", _patched_global_meta_crash)
            with pytest.raises(BaseException, match="hard crash before journal delete"):
                repo1.migrate_legacy_catalog_shards(max_shards=1)
        else:
            res1 = repo1.migrate_legacy_catalog_shards(max_shards=1)
            assert res1["unresolvedShards"] == []

        # Finalized manifest is migrated & inline records are gone, while stale journal still exists.
        m_mid = repo1._catalog_col(db).document(src_sid).get().to_dict()
        assert m_mid["migratedToPerRecordDocs"] is True
        assert m_mid["records"] == {}
        assert orig_global_meta(db, journal_doc_id).get().exists is True

        # Retry on fresh repo MUST preserve both migrated records and delete the stale journal.
        repo2 = EiV3Repository(prefix=f"pass17_j_{mode}", db_override=db)
        monkeypatch.setattr(repo2, "_require_db", lambda _ntx=no_tx: _ntx)
        res2 = repo2.migrate_legacy_catalog_shards(max_shards=0, start_after_shard="shard_07")
        assert res2["unresolvedShards"] == []
        assert res2["hasMore"] is False
        assert res2["retryable"] is False
        assert repo2._catalog_record_doc(db, src_sid, same_cid).get().exists is True
        assert repo2._catalog_record_doc(db, src_sid, cross_mk).get().exists is True
        assert repo2._global_meta_doc(db, journal_doc_id).get().exists is False
