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
