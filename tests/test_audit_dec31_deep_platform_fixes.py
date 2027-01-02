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
from ei.v3_models import CatalogRecordV3, CatalogShardV3, EiV3Event, ProviderPresenceV3, UserUnderstandingProfileV3
from ei.v3_repository import EiV3Repository, _shard_id_for_media_key
from tests.test_support import (
    NonTransactionalFirestore,
    catalog_redirect,
    catalog_shard_seed,
    generate_rsa_jwk,
    make_catalog_record,
    make_ei_v3_repository,
    make_sqlite_client,
    make_test_client,
    mint_appcheck_token,
    pick_catalog_id_for_shard,
    request_headers,
)


def record_json(canonical_id: str, *, media_key: str | None = None, title: str = "Title", **kwargs: Any) -> Dict[str, Any]:
    return make_catalog_record(canonical_id, media_key=media_key, title=title, **kwargs).model_dump(mode="json")


def mb_providers(
    item_id: str,
    *,
    media_key: str | None = None,
    stream_status: str = "UNKNOWN",
    **kwargs: Any,
) -> Dict[str, ProviderPresenceV3]:
    return {
        "moviebox": ProviderPresenceV3(
            providerId="moviebox",
            providerItemId=item_id,
            mediaKey=media_key or f"moviebox:{item_id}",
            streamStatus=stream_status,
            **kwargs,
        )
    }


def legacy_meta_payload(
    repo: EiV3Repository,
    source_shard: str,
    source_key: str,
    canonical_id: str,
    *,
    media_key: str | None = None,
    title: str = "Title",
    include_payload_canon: bool = True,
    **kwargs: Any,
) -> Dict[str, Any]:
    payload = record_json(canonical_id, media_key=media_key, title=title, **kwargs)
    canon = repo._canon_json(payload)
    meta: Dict[str, Any] = {"sourceShard": source_shard, "sourceKey": source_key, "sourceCanon": canon}
    if include_payload_canon:
        meta["payloadCanon"] = canon
    payload["_legacyMigrationMeta"] = meta
    return payload


def pick_cids(target_sid: str, start: int, count: int) -> List[str]:
    out: List[str] = []
    n = start
    while len(out) < count:
        cand = f"imdb:tt{n}"
        n += 1
        if _shard_id_for_media_key(cand) == target_sid:
            out.append(cand)
    return out


def pick_other_shard_cid(exclude_sid: str, start: int) -> tuple[str, str]:
    for n in range(start, start + 1000):
        cand = f"imdb:tt{n}"
        sid = _shard_id_for_media_key(cand)
        if sid != exclude_sid:
            return cand, sid
    raise AssertionError(f"Could not find cid outside {exclude_sid}")


def seed_catalog_case(
    prefix: str,
    *,
    db: Any = None,
    shards: Dict[str, Dict[str, Any]] | None = None,
    record_docs: List[tuple[str, str, Dict[str, Any]]] | None = None,
    redirects: Dict[str, str] | None = None,
    publish_state: Dict[str, Any] | None = None,
    serving_pool: Dict[str, Any] | None = None,
    journals: Dict[str, Dict[str, Any]] | None = None,
) -> tuple[Any, EiV3Repository]:
    db_obj = db if db is not None else make_sqlite_client()
    repo = make_ei_v3_repository(prefix, db=db_obj)
    for sid, cid, payload in record_docs or ():
        repo._catalog_record_doc(db_obj, sid, cid).set(payload)
    for sid, shard_doc in (shards or {}).items():
        repo._catalog_col(db_obj).document(sid).set(shard_doc)
    for src, dst in (redirects or {}).items():
        repo._catalog_redirect_doc(db_obj, src).set(catalog_redirect(src, dst))
    if serving_pool is not None:
        repo._catalog_col(db_obj).document("serving_pool").set(serving_pool)
    if publish_state is not None:
        repo._global_meta_doc(db_obj, "catalog_publish_state").set(publish_state)
    for src_sid, j_payload in (journals or {}).items():
        repo._global_meta_doc(db_obj, f"catalog_migration_journal_{src_sid}").set(j_payload)
    return db_obj, repo


def intercept_tx_once(monkeypatch: Any, repo: EiV3Repository, target_name: str, hook: Any) -> Dict[str, Any]:
    return intercept_tx(monkeypatch, repo, target_name, hook, once=True)


def intercept_tx(
    monkeypatch: Any,
    repo: EiV3Repository,
    target_name: str,
    hook: Any,
    *,
    once: bool = False,
) -> Dict[str, Any]:
    orig = repo._run_db_tx
    state: Dict[str, Any] = {"done": False, "count": 0, "orig": orig}

    def _wrapped(db: Any, fb_fs: Any, fn: Any):
        if getattr(fn, "__name__", "") == target_name and (not once or not state["done"]):
            state["done"] = True
            state["count"] += 1
            hook(db, fb_fs, fn, state["count"])
        return orig(db, fb_fs, fn)

    monkeypatch.setattr(repo, "_run_db_tx", _wrapped)
    return state


def bump_publish_state(
    repo: EiV3Repository,
    db: Any,
    *,
    shard_id: str | None = None,
    keep_flags: bool = False,
    clear_pending: bool = False,
    serving_pool_needed: bool | None = None,
) -> int:
    pm_ref = repo._global_meta_doc(db, "catalog_publish_state")
    pm = pm_ref.get().to_dict() or {"generation": 0, "shardGenerations": {}}
    sgs = dict(pm.get("shardGenerations") or {})
    if shard_id is not None:
        sgs[shard_id] = int(sgs.get(shard_id) or 0) + 1
    new_gen = int(pm.get("generation") or 0) + 1
    doc: Dict[str, Any] = {"generation": new_gen, "shardGenerations": sgs}
    if keep_flags:
        doc["servingPoolRebuildNeeded"] = bool(pm.get("servingPoolRebuildNeeded"))
        doc["pendingDestManifestShards"] = list(pm.get("pendingDestManifestShards") or [])
    if serving_pool_needed is not None:
        doc["servingPoolRebuildNeeded"] = serving_pool_needed
    if clear_pending:
        doc["pendingDestManifestShards"] = []
    pm_ref.set(doc)
    return new_gen


class _NoTxDocInterceptDb:
    """Non-transactional Firestore wrapper intercepting doc set/delete calls by doc_id."""

    def __init__(self, inner: Any, *, on_set: Any = None, on_delete: Any = None) -> None:
        self._inner = inner
        self._on_set = on_set
        self._on_delete = on_delete

    def collection(self, name: str) -> Any:
        inner_col = self._inner.collection(name)
        on_set, on_delete = self._on_set, self._on_delete

        class _Doc:
            def __init__(self, ref: Any, doc_id: str) -> None:
                self._ref = ref
                self._doc_id = doc_id

            def set(self, data: Any, merge: bool = False) -> Any:
                if on_set is not None:
                    on_set(self._doc_id, data, merge)
                return self._ref.set(data, merge=merge)

            def delete(self) -> Any:
                if on_delete is not None:
                    on_delete(self._doc_id)
                return self._ref.delete()

            def __getattr__(self, attr: str) -> Any:
                return getattr(self._ref, attr)

        class _Col:
            def document(self, doc_id: str) -> Any:
                return _Doc(inner_col.document(doc_id), doc_id)

            def __getattr__(self, attr: str) -> Any:
                return getattr(inner_col, attr)

        return _Col()

    def __getattr__(self, name: str) -> Any:
        if name in ("transaction", "sql_transaction"):
            raise AttributeError(name)
        return getattr(self._inner, name)


def test_ei_v3_ingest_events_persists_dirty_profile_to_sqlite():
    """Critical #1: ingest_events must not pre-populate _profiles_by_scope before save_profile()."""
    db = make_sqlite_client()
    repo = make_ei_v3_repository("test_ei", db=db)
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
    repo2 = make_ei_v3_repository("test_ei", db=db)
    loaded = repo2.get_profile(scope)
    assert loaded is not None
    assert loaded.dirty is True
    assert loaded.dirtySignalCount == 1
    assert loaded.totalSignalsProcessed == 1


def test_ei_v3_catalog_list_length_clamping_and_corrupt_record_resilience():
    """Critical #2: oversized merged catalog arrays clamp to schema bounds and corrupt records don't abort shard load."""
    db = make_sqlite_client()
    repo = make_ei_v3_repository("test_cat", db=db)

    rec1 = make_catalog_record(
        "imdb:tt1234567",
        media_key="moviebox:101",
        title="Test Film",
        productionCountries=["US", "GB", "FR", "DE", "IT", "ES", "JP", "KR"],
        cinemaIndustryClusters=["HOLLYWOOD", "EUROPEAN_CINEMA", "KOREAN_CINEMA", "JAPANESE_CINEMA", "NOLLYWOOD", "BOLLYWOOD"],
        regionalOriginSources=["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"],
    )
    rec2 = make_catalog_record(
        "imdb:tt1234567",
        media_key="moviebox:101",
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
    repo.upsert_catalog_records([merged])
    shard_id = _shard_id_for_media_key("imdb:tt1234567")
    db.collection(f"test_cat_ei_v3_catalog/{shard_id}/records").document("corrupt_doc").set(
        {"canonicalId": "corrupt_doc", "imdbRating": "NOT_A_FLOAT_AND_INVALID_SCHEMA", "releaseYear": "bad"}
    )
    repo2 = make_ei_v3_repository("test_cat", db=db)
    shards = repo2._load_catalog_shards()
    assert "imdb:tt1234567" in shards[shard_id].records


def test_ei_v3_link_guest_migrates_profile_even_with_events():
    """High: link_guest_to_account_v3 must not let ingest_events mask an empty destination account profile."""
    db = make_sqlite_client()
    repo = make_ei_v3_repository("test_link", db=db)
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
    db = make_sqlite_client()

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

    db_path = tmp_path / "cohort_meta_test.db"
    db = make_sqlite_client(db_path)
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

    db = make_sqlite_client()
    repo = make_ei_v3_repository("test_fb_link", db=db)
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

    db = make_sqlite_client()
    v3_repo = make_ei_v3_repository("test_del", db=db)
    monkeypatch.setattr(ei_v3_repo_mod, "get_ei_v3_repository", lambda: v3_repo)
    monkeypatch.setattr(ei_v3_routes_mod, "get_ei_v3_repository", lambda: v3_repo)
    client = make_test_client()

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
    db = make_sqlite_client()
    repo = make_ei_v3_repository("test_conc_link", db=db)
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
    db = make_sqlite_client()
    worker_a = make_ei_v3_repository("test_cat_tx", db=db)
    worker_b = make_ei_v3_repository("test_cat_tx", db=db)

    base = make_catalog_record(
        "imdb:tt9999999",
        media_key="moviebox:9999",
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
    reader = make_ei_v3_repository("test_cat_tx", db=db)
    durable = reader.resolve_catalog_record("moviebox:9999")
    assert durable is not None
    assert durable.synopsis == "A rich verified synopsis written concurrently by worker A."
    assert durable.hydrationStatus == "COMPLETE"
    assert durable.providers["moviebox"].streamStatus == "PLAYABLE"


def test_sqlite_firestore_set_merge_preserves_dotted_keys_and_update_replaces_maps():
    """Finding #6: set(merge=True) preserves literal dotted keys; update() replaces maps & expands dotted paths."""
    db = make_sqlite_client()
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

    db = make_sqlite_client()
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
    db = make_sqlite_client(db_path)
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

    private_key, _ = generate_rsa_jwk("k1")
    token = mint_appcheck_token(
        private_key,
        kid="k1",
        app_id="app",
        aud="projects/936855916350",
        exp_offset=300,
    )
    resp = make_test_client().get("/home", headers=request_headers(app_check=token))
    assert resp.status_code == 503


@pytest.mark.parametrize("playable", [True, False])
def test_catalog_upgrade_merges_live_weak_record_before_deletion(playable):
    db = make_sqlite_client()
    upgrading = make_ei_v3_repository("upgrade_catalog", db=db)
    playback = make_ei_v3_repository("upgrade_catalog", db=db)
    weak = make_catalog_record(
        "moviebox:101", providerId="moviebox",
        titleId="101", title="Upgrade Me", metadataVersion="weak",
        providers={"moviebox": ProviderPresenceV3(
            providerId="moviebox", providerItemId="101", media_key="moviebox:101",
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
    reader = make_ei_v3_repository("upgrade_catalog", db=db)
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
    from storage.sqlite_firestore import SqliteTransaction

    db = make_sqlite_client()
    repo = make_ei_v3_repository("chunk_catalog", db=db)
    weak_records = [
        make_catalog_record(f"moviebox:{i}", title=f"Title {i}")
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
    db = make_sqlite_client()
    first = make_ei_v3_repository("index_catalog", db=db)
    stale = make_ei_v3_repository("index_catalog", db=db)
    base = make_catalog_record("moviebox:222", title="Alias Target")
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
    db = make_sqlite_client()
    repo = make_ei_v3_repository("link_preferences", db=db)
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

    from ei import routes
    from ei.models import SyncEntityEnvelope
    from ei.repository import EiPersistenceError, InMemoryEiRepository

    guest, account = "guest:link-retry", "account:link-retry"
    v2_repo = InMemoryEiRepository()
    v2_repo.upsert_sync_items(guest, [
        SyncEntityEnvelope(entityType="movie_watchlist", entityId="movie", updatedAtMs=1),
    ])
    db = make_sqlite_client()
    v3_repo = make_ei_v3_repository("link_retry", db=db)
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
    client = make_test_client(app)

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
    db = make_sqlite_client()
    repo = make_ei_v3_repository("pass3_link_race", db=db)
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
    db = make_sqlite_client()
    repo = make_ei_v3_repository("pass3_link_mod", db=db)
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
    db = make_sqlite_client()
    writer = make_ei_v3_repository("pass3_redir", db=db)
    stale = make_ei_v3_repository("pass3_redir", db=db)

    weak = make_catalog_record(
        "moviebox:500",
        providerId="moviebox",
        titleId="500",
        title="Redirect Target",
        providers={"moviebox": ProviderPresenceV3(providerId="moviebox", providerItemId="500", lastVerifiedAtMs=10)},
    )
    writer.upsert_catalog_records([weak])
    stale._load_catalog_shards()

    stale_worker2 = make_ei_v3_repository("pass3_redir", db=db)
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
    writer._catalog_redirect_doc(db, "cycle:a").set(catalog_redirect("cycle:a", "cycle:b"))
    writer._catalog_redirect_doc(db, "cycle:b").set(catalog_redirect("cycle:b", "cycle:a"))
    with db.transaction() as tx:
        resolved, hops, resolved_ok = writer._follow_catalog_redirect_in_tx(db, tx, "cycle:a")
    assert resolved in {"cycle:a", "cycle:b"}
    assert hops <= 4
    assert resolved_ok is False


def test_pass3_concurrent_catalog_publish_rebuilds_from_db_and_rejects_stale_gen(monkeypatch):
    db = make_sqlite_client()
    worker_a = make_ei_v3_repository("pass3_pub", db=db)
    worker_b = make_ei_v3_repository("pass3_pub", db=db)

    rec_a = make_catalog_record("imdb:tt0001001", media_key="moviebox:1001", title="Title A")
    rec_b = make_catalog_record("imdb:tt0001002", media_key="moviebox:1002", title="Title B")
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
    db = make_sqlite_client()
    fresh = make_ei_v3_repository("pass3_meta", db=db)
    stale = make_ei_v3_repository("pass3_meta", db=db)

    v1 = make_catalog_record(
        "imdb:tt0002001",
        media_key="moviebox:2001",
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

    reader = make_ei_v3_repository("pass3_meta", db=db)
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
    db = make_sqlite_client()
    repo = make_ei_v3_repository("pass3_neg_attr", db=db)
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

    db = make_sqlite_client()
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
    rec_a = make_catalog_record("imdb:tt4000001", media_key="moviebox:4001", title="Inline A", synopsis="Old A")
    sid_a = _shard_id_for_media_key(rec_a.canonicalId)
    rec_b_id = pick_cids(sid_a, 4002, 1)[0]
    rec_b = make_catalog_record(rec_b_id, media_key=f"moviebox:{rec_b_id.split('tt')[1]}", title="Inline B", synopsis="Keep B")
    cand_weak = next(f"moviebox:{n}" for n in range(4200, 4400) if _shard_id_for_media_key(f"moviebox:{n}") == sid_a)
    rec_c_weak = make_catalog_record(cand_weak, title="Inline C", synopsis="Legacy C synopsis")

    db, repo = seed_catalog_case(
        "pass4_inline_shard",
        shards={
            sid_a: catalog_shard_seed(
                sid_a,
                records={
                    rec_a.canonicalId: rec_a.model_dump(mode="json"),
                    rec_b.canonicalId: rec_b.model_dump(mode="json"),
                    rec_c_weak.canonicalId: rec_c_weak.model_dump(mode="json"),
                },
            )
        },
    )

    repo.upsert_catalog_records([
        rec_a.model_copy(update={"synopsis": "Updated A"}),
        rec_c_weak.model_copy(update={"canonicalId": "imdb:tt4000003", "imdbId": "tt4000003", "synopsis": ""}),
    ])

    manifest = repo._catalog_col(db).document(sid_a).get().to_dict()
    assert rec_a.canonicalId not in manifest["records"]
    assert rec_c_weak.canonicalId not in manifest["records"]
    assert rec_b.canonicalId in manifest["records"]
    assert manifest["migratedToPerRecordDocs"] is False
    assert rec_b.canonicalId in manifest["canonicalIds"]
    assert rec_c_weak.canonicalId not in manifest["canonicalIds"]

    pool_ids = {r["canonicalId"] for r in repo._catalog_col(db).document("serving_pool").get().to_dict()["records"]}
    assert {rec_a.canonicalId, rec_b.canonicalId, "imdb:tt4000003"}.issubset(pool_ids)
    assert rec_c_weak.canonicalId not in pool_ids

    assert repo._catalog_redirect_doc(db, rec_c_weak.canonicalId).get().to_dict()["redirectTo"] == "imdb:tt4000003"
    sid_c_new = _shard_id_for_media_key("imdb:tt4000003")
    assert repo._catalog_record_doc(db, sid_c_new, "imdb:tt4000003").get().to_dict()["synopsis"] == "Legacy C synopsis"

    loaded = make_ei_v3_repository("pass4_inline_shard", db=db)._load_catalog_shards()
    assert loaded[sid_a].records[rec_a.canonicalId].synopsis == "Updated A"
    assert loaded[sid_a].records[rec_b.canonicalId].synopsis == "Keep B"
    assert rec_c_weak.canonicalId not in loaded[sid_a].records

    repo.upsert_catalog_records([rec_b.model_copy(update={"synopsis": "Updated B"})])
    manifest_after = repo._catalog_col(db).document(sid_a).get().to_dict()
    assert manifest_after["records"] == {}
    assert manifest_after["migratedToPerRecordDocs"] is True


def test_pass4_playback_outcome_on_unmigrated_inline_record_migrates_safely():
    now_ms = int(time.time() * 1000)
    rec_a = make_catalog_record(
        "imdb:tt5000001", media_key="moviebox:5001", providerId="moviebox", titleId="5001",
        title="Inline Outcome A", providers=mb_providers("5001"),
    )
    sid = _shard_id_for_media_key(rec_a.canonicalId)
    rec_b_id = pick_cids(sid, 5002, 1)[0]
    rec_b_num = rec_b_id.split("tt")[1]
    rec_b = make_catalog_record(
        rec_b_id, media_key=f"moviebox:{rec_b_num}", providerId="moviebox", titleId=rec_b_num,
        title="Inline Outcome B",
        providers=mb_providers(rec_b_num, stream_status="PLAYABLE", streamVerifiedAtMs=now_ms, lastVerifiedAtMs=now_ms),
    )

    db, repo = seed_catalog_case(
        "pass4_inline_outcome",
        shards={sid: catalog_shard_seed(sid, records={rec_a.canonicalId: rec_a.model_dump(mode="json"), rec_b.canonicalId: rec_b.model_dump(mode="json")})},
    )
    repo._load_catalog_shards()
    repo._serving_pool_records = [rec_a, rec_b]

    out_a = repo.record_provider_stream_outcome("moviebox", "5001", playable=True)
    assert out_a is not None and out_a.canonicalId == rec_a.canonicalId
    assert out_a.providers["moviebox"].streamStatus == "PLAYABLE"

    a_doc = repo._catalog_record_doc(db, sid, rec_a.canonicalId).get()
    assert a_doc.exists is True
    assert a_doc.to_dict()["providers"]["moviebox"]["streamStatus"] == "PLAYABLE"
    manifest = repo._catalog_col(db).document(sid).get().to_dict()
    assert rec_a.canonicalId not in manifest["records"] and rec_b.canonicalId in manifest["records"]
    assert manifest["migratedToPerRecordDocs"] is False
    assert {r.canonicalId for r in repo._serving_pool_records} == {rec_a.canonicalId, rec_b.canonicalId}

    out_b = repo.record_provider_stream_outcome("moviebox", rec_b_num, playable=True)
    assert out_b is not None and out_b.canonicalId == rec_b.canonicalId
    assert rec_b.canonicalId in repo._catalog_shards[sid].records
    assert {r.canonicalId for r in repo._serving_pool_records} == {rec_a.canonicalId, rec_b.canonicalId}


def test_pass4_alias_chunking_merges_deletes_and_redirects_91_plus_aliases():
    db, repo = seed_catalog_case("pass4_alias_chunk")
    target_imdb, target_cid = "tt9191919", "imdb:tt9191919"
    alias_cids = [f"moviebox:alias_{i:03d}" for i in range(95)]
    repo.upsert_catalog_records([
        make_catalog_record(
            aid, providerId="moviebox", titleId=f"alias_{i:03d}", title=f"Alias Movie {i:03d}",
            releaseYear=1920 + i, keywords=[f"kw_{i:03d}"],
            providers=mb_providers(f"alias_{i:03d}", media_key=aid),
        )
        for i, aid in enumerate(alias_cids)
    ])
    for aid in alias_cids:
        assert repo._catalog_record_doc(db, _shard_id_for_media_key(aid), aid).get().exists is True

    repo.upsert_catalog_records([
        make_catalog_record(
            target_cid, imdbId=target_imdb, media_key=aid, providerId="moviebox",
            titleId=f"alias_{i:03d}", title="Unified Canonical Title", keywords=[f"kw_{i:03d}"],
        )
        for i, aid in enumerate(alias_cids)
    ])

    assert repo._catalog_record_doc(db, _shard_id_for_media_key(target_cid), target_cid).get().exists is True
    for aid in alias_cids:
        assert repo._catalog_record_doc(db, _shard_id_for_media_key(aid), aid).get().exists is False, f"alias not deleted: {aid}"
        redir = repo._catalog_redirect_doc(db, aid).get()
        assert redir.exists is True, f"alias missing redirect: {aid}"
        assert redir.to_dict()["redirectTo"] == target_cid


def test_pass4_lost_publication_race_invalidates_scoring_index(monkeypatch):
    db, worker_a = seed_catalog_case("pass4_score_race")
    worker_b = make_ei_v3_repository("pass4_score_race", db=db)

    rec_0 = make_catalog_record("imdb:tt6000000", media_key="moviebox:6000", title="Seed Title")
    rec_a = make_catalog_record("imdb:tt6000001", media_key="moviebox:6001", title="Race Title A")
    rec_b = make_catalog_record("imdb:tt6000002", media_key="moviebox:6002", title="Race Title B")
    worker_a.upsert_catalog_records([rec_0])
    initial_idx = worker_a.get_catalog_scoring_index()
    assert initial_idx is not None and {e.canonicalId for e in initial_idx} == {rec_0.canonicalId}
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
    assert worker_a._catalog_cache_exp == 0.0 and worker_a._serving_pool_cache_exp == 0.0
    assert worker_a._scoring_index is None and worker_a._scoring_index_pos == {} and worker_a._scoring_index_exp == 0.0

    rebuilt = worker_a.get_catalog_scoring_index()
    assert rebuilt is not None
    assert {e.canonicalId for e in rebuilt} == {rec_0.canonicalId, rec_a.canonicalId, rec_b.canonicalId}


def test_pass4_conflicting_media_attribution_merges_imported_topics_and_supports_undo(monkeypatch):
    from ei.repository import InMemoryEiRepository
    from ei.v3_models import FeedbackEventV3
    from ei.v3_understanding import apply_feedback_events_to_profile_v3

    monkeypatch.setattr("ei.v3_repository.get_ei_repository", InMemoryEiRepository)
    _db, repo = seed_catalog_case("pass4_neg_merge")
    guest, account = "guest:neg_p4", "account:neg_p4"

    repo.save_profile(account, UserUnderstandingProfileV3(
        scopeKey=account, summaryNarrative="Account profile",
        negativePreferences={"drama": 1.2, "title:movie:conflict": 1.6},
        negativeGenreAttribution={"movie:conflict": {"drama": 0.4}},
    ))
    repo.save_profile(guest, UserUnderstandingProfileV3(
        scopeKey=guest, summaryNarrative="Guest profile",
        negativePreferences={"drama": 0.8, "horror": 0.4, "title:movie:conflict": 1.6},
        negativeGenreAttribution={"movie:conflict": {"drama": 0.9, "horror": 0.4, "thriller": 0.3}},
    ))

    repo.link_guest_to_account_v3(guest, account)
    linked = repo.get_profile(account)
    assert linked is not None
    assert linked.negativeGenreAttribution["movie:conflict"] == {"drama": 0.4, "horror": 0.4}
    assert linked.negativePreferences["drama"] == 1.2 and linked.negativePreferences["horror"] == 0.4

    after_undo, _, _ = apply_feedback_events_to_profile_v3(
        linked,
        [FeedbackEventV3(feedbackId="fb_undo_p4", recommendationId="rec_undo_p4", scopeKey=account, mediaKey="movie:conflict", action="reaction_cleared", createdAtMs=50)],
    )
    assert "horror" not in after_undo.negativePreferences
    assert after_undo.negativePreferences["drama"] == pytest.approx(0.8)
    assert "movie:conflict" not in after_undo.negativeGenreAttribution


def test_pass5_concurrent_publisher_excludes_durable_redirected_inline_alias(monkeypatch):
    alias_a = make_catalog_record("moviebox:p5_alias_a", providerId="moviebox", titleId="p5_alias_a", title="Stale Inline Alias A")
    sid = _shard_id_for_media_key(alias_a.canonicalId)
    sib_id, keep_inline_id, late_alias_id, writer_b_id = pick_cids(sid, 7000010, 4)

    sib_b = make_catalog_record(sib_id, media_key="moviebox:p5_sib_b", title="Keep Inline B")
    keep_inline = make_catalog_record(keep_inline_id, media_key="moviebox:p5_self_mk", title="Canonical Inline With Redirected MediaKey")
    late_alias = make_catalog_record(late_alias_id, media_key="moviebox:p5_late_alias", title="Late Redirected Inline Alias")
    canonical_a = make_catalog_record("imdb:tt7000001", media_key="moviebox:p5_alias_a", title="Upgraded Canonical A")
    writer_b_rec = make_catalog_record(writer_b_id, media_key="moviebox:p5_writer_b", title="Writer B Unrelated Record")

    db, writer_a = seed_catalog_case(
        "pass5_redir_race",
        shards={
            sid: catalog_shard_seed(
                sid,
                records={
                    alias_a.canonicalId: alias_a.model_dump(mode="json"),
                    sib_b.canonicalId: sib_b.model_dump(mode="json"),
                    keep_inline.canonicalId: keep_inline.model_dump(mode="json"),
                    late_alias.canonicalId: late_alias.model_dump(mode="json"),
                },
            )
        },
        record_docs=[(_shard_id_for_media_key(canonical_a.canonicalId), canonical_a.canonicalId, canonical_a.model_dump(mode="json"))],
        redirects={alias_a.canonicalId: canonical_a.canonicalId, keep_inline.mediaKey: keep_inline.canonicalId},
    )
    writer_b = make_ei_v3_repository("pass5_redir_race", db=db)

    orig_load_durable = writer_b._load_durable_catalog_shards_from_db
    injected = {"done": False}

    def load_then_commit_late_redirect(*args, **kwargs):
        res = orig_load_durable(*args, **kwargs)
        if not injected["done"]:
            injected["done"] = True
            writer_a._catalog_redirect_doc(db, late_alias.canonicalId).set(catalog_redirect(late_alias.canonicalId, "imdb:tt7000999"))
        return res

    monkeypatch.setattr(writer_b, "_load_durable_catalog_shards_from_db", load_then_commit_late_redirect)
    writer_b.upsert_catalog_records([writer_b_rec])
    assert injected["done"] is True

    manifest = writer_b._catalog_col(db).document(sid).get().to_dict()
    assert alias_a.canonicalId not in manifest["records"] and alias_a.canonicalId not in manifest["canonicalIds"]
    assert late_alias.canonicalId not in manifest["records"] and late_alias.canonicalId not in manifest["canonicalIds"]
    assert sib_b.canonicalId in manifest["records"] and keep_inline.canonicalId in manifest["records"]
    assert manifest["migratedToPerRecordDocs"] is False

    pool_ids = {r["canonicalId"] for r in writer_b._catalog_col(db).document("serving_pool").get().to_dict()["records"]}
    assert alias_a.canonicalId not in pool_ids and late_alias.canonicalId not in pool_ids
    assert {canonical_a.canonicalId, sib_b.canonicalId, keep_inline.canonicalId, writer_b_rec.canonicalId}.issubset(pool_ids)


def test_pass5_playback_migration_between_manifest_read_and_stream_not_lost(monkeypatch):
    rec = make_catalog_record(
        "imdb:tt7100001", media_key="moviebox:7101", providerId="moviebox", titleId="7101",
        title="Playback Migration Race", providers=mb_providers("7101"),
    )
    sid = _shard_id_for_media_key(rec.canonicalId)
    db, repo = seed_catalog_case("pass5_mig_order", shards={sid: catalog_shard_seed(sid, records={rec.canonicalId: rec.model_dump(mode="json")})})

    events: List[str] = []
    migrated_in_gap = {"done": False}
    orig_catalog_col, orig_records_col = repo._catalog_col, repo._catalog_records_col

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
            return _RecordingDocRef(doc) if doc_id == sid else doc

        def __getattr__(self, name):
            return getattr(self._inner, name)

    class _RecordingSubCol:
        def __init__(self, inner):
            self._inner = inner

        def stream(self, *args, **kwargs):
            events.append("subcol_stream")
            if not migrated_in_gap["done"]:
                migrated_in_gap["done"] = True
                repo._catalog_col, repo._catalog_records_col = orig_catalog_col, orig_records_col
                try:
                    out = repo.record_provider_stream_outcome("moviebox", "7101", playable=True)
                    assert out is not None and out.providers["moviebox"].streamStatus == "PLAYABLE"
                finally:
                    repo._catalog_col, repo._catalog_records_col = _wrapped_catalog_col, _wrapped_records_col
            return self._inner.stream(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def _wrapped_catalog_col(db_arg):
        return _RecordingCatalogCol(orig_catalog_col(db_arg))

    def _wrapped_records_col(db_arg, shard_id):
        sub = orig_records_col(db_arg, shard_id)
        return _RecordingSubCol(sub) if shard_id == sid else sub

    monkeypatch.setattr(repo, "_catalog_col", _wrapped_catalog_col)
    monkeypatch.setattr(repo, "_catalog_records_col", _wrapped_records_col)

    loaded, _ = repo._load_durable_catalog_shards_from_db(db, [sid])
    assert migrated_in_gap["done"] is True and events == ["manifest_get", "subcol_stream"]
    assert loaded[sid].records[rec.canonicalId].providers["moviebox"].streamStatus == "PLAYABLE"
    assert loaded[sid].migratedToPerRecordDocs is True

    rec_inline_only = make_catalog_record("imdb:tt7100002", media_key="moviebox:7102", title="Still Inline During Stream")
    sid2 = _shard_id_for_media_key(rec_inline_only.canonicalId)
    monkeypatch.setattr(repo, "_catalog_col", orig_catalog_col)
    monkeypatch.setattr(repo, "_catalog_records_col", orig_records_col)
    repo._catalog_col(db).document(sid2).set(catalog_shard_seed(sid2, records={rec_inline_only.canonicalId: rec_inline_only.model_dump(mode="json")}))
    loaded2, _ = repo._load_durable_catalog_shards_from_db(db, [sid2])
    assert rec_inline_only.canonicalId in loaded2[sid2].records
    assert loaded2[sid2].migratedToPerRecordDocs is False


def test_pass5_cold_sqlite_scoring_index_and_hydration_include_inline_with_precedence_and_redirects():
    prefix = "pass5_cold_sqlite"
    rec_a_stale = make_catalog_record("imdb:tt7200001", media_key="moviebox:7201", title="Stale Inline A", providers=mb_providers("7201"))
    rec_a_fresh = rec_a_stale.model_copy(update={"title": "Fresh Per-Record A", "providers": mb_providers("7201", stream_status="PLAYABLE")})
    rec_b_inline = make_catalog_record("imdb:tt7200002", media_key="moviebox:7202", title="Inline Sibling B")
    rec_c_alias = make_catalog_record("moviebox:7203", title="Redirected Inline Alias C")
    sid = _shard_id_for_media_key(rec_a_stale.canonicalId)

    db, _seed = seed_catalog_case(
        prefix,
        shards={
            sid: catalog_shard_seed(
                sid,
                canonical_ids=["alt_inline_b", rec_a_stale.canonicalId, rec_c_alias.canonicalId],
                records={
                    rec_a_stale.canonicalId: rec_a_stale.model_dump(mode="json"),
                    "alt_inline_b": rec_b_inline.model_dump(mode="json"),
                    rec_c_alias.canonicalId: rec_c_alias.model_dump(mode="json"),
                },
            )
        },
        record_docs=[(sid, rec_a_fresh.canonicalId, rec_a_fresh.model_dump(mode="json"))],
        redirects={rec_c_alias.canonicalId: "imdb:tt7200099"},
    )

    idx = make_ei_v3_repository(prefix, db=db).get_catalog_scoring_index()
    assert idx is not None and len(idx) == 2
    by_id = {e.canonicalId: e for e in idx}
    assert set(by_id) == {rec_a_fresh.canonicalId, rec_b_inline.canonicalId}
    assert by_id[rec_a_fresh.canonicalId].title == "Fresh Per-Record A" and by_id[rec_a_fresh.canonicalId].hasPlayable is True
    assert by_id[rec_b_inline.canonicalId].title == "Inline Sibling B" and rec_c_alias.canonicalId not in by_id

    hydrated = make_ei_v3_repository(prefix, db=db).get_catalog_records_by_ids([
        rec_a_fresh.canonicalId, "alt_inline_b", rec_b_inline.canonicalId, rec_b_inline.mediaKey,
    ])
    assert hydrated[rec_a_fresh.canonicalId].title == "Fresh Per-Record A"
    assert hydrated["alt_inline_b"].canonicalId == rec_b_inline.canonicalId
    assert hydrated[rec_b_inline.canonicalId].title == "Inline Sibling B"
    assert hydrated[rec_b_inline.mediaKey].canonicalId == rec_b_inline.canonicalId

    seed_catalog_case("pass5_all_inline", db=db, shards={sid: catalog_shard_seed(sid, records={rec_b_inline.canonicalId: rec_b_inline.model_dump(mode="json")})})
    inline_idx = make_ei_v3_repository("pass5_all_inline", db=db).get_catalog_scoring_index()
    assert inline_idx is not None and [e.canonicalId for e in inline_idx] == [rec_b_inline.canonicalId]


def test_pass5_alternate_inline_key_deduplicates_by_canonical_id_and_media_key():
    prefix = "pass5_alt_inline_dedup"
    rec_1_stale = make_catalog_record("imdb:tt7300001", media_key="moviebox:7301", title="Stale Alt Key CID", synopsis="Old")
    rec_1_fresh = rec_1_stale.model_copy(update={"title": "Fresh Subdoc 1", "synopsis": "New"})
    sid = _shard_id_for_media_key(rec_1_fresh.canonicalId)
    rec_2_id = pick_cids(sid, 7300002, 1)[0]
    rec_2_stale = make_catalog_record("moviebox:7302", title="Stale Alt Key MediaKey", synopsis="Old MK")
    rec_2_fresh = make_catalog_record(rec_2_id, media_key="moviebox:7302", title="Fresh Subdoc 2", synopsis="New MK")

    inline_map = {"legacy_alt_cid": rec_1_stale.model_dump(mode="json"), "legacy_alt_mk": rec_2_stale.model_dump(mode="json")}
    db, _seed = seed_catalog_case(
        prefix,
        shards={sid: catalog_shard_seed(sid, records=inline_map)},
        record_docs=[
            (sid, rec_1_fresh.canonicalId, rec_1_fresh.model_dump(mode="json")),
            (sid, rec_2_fresh.canonicalId, rec_2_fresh.model_dump(mode="json")),
        ],
    )

    assert EiV3Repository._filter_remaining_inline_records(
        inline_map,
        migrated_cids={rec_1_fresh.canonicalId, rec_2_fresh.canonicalId},
        removed_cids=set(),
        migrated_media_keys={rec_1_fresh.mediaKey, rec_2_fresh.mediaKey},
    ) == {}

    reader = make_ei_v3_repository(prefix, db=db)
    loaded = reader._load_catalog_shards()
    assert set(loaded[sid].records) == {rec_1_fresh.canonicalId, rec_2_fresh.canonicalId}
    assert loaded[sid].records[rec_1_fresh.canonicalId].title == "Fresh Subdoc 1"
    assert loaded[sid].records[rec_2_fresh.canonicalId].title == "Fresh Subdoc 2"
    assert loaded[sid].migratedToPerRecordDocs is True

    durable, _ = reader._load_durable_catalog_shards_from_db(db, [sid])
    assert set(durable[sid].records) == {rec_1_fresh.canonicalId, rec_2_fresh.canonicalId}
    assert durable[sid].migratedToPerRecordDocs is True

    idx = make_ei_v3_repository(prefix, db=db).get_catalog_scoring_index()
    assert idx is not None and {e.canonicalId: e.title for e in idx} == {
        rec_1_fresh.canonicalId: "Fresh Subdoc 1",
        rec_2_fresh.canonicalId: "Fresh Subdoc 2",
    }

    rec_3 = make_catalog_record("imdb:tt7300003", media_key="moviebox:7303", title="Unmigrated Alt")
    sid3 = _shard_id_for_media_key(rec_3.canonicalId)
    seed_catalog_case("pass5_alt_inline_unmig", db=db, shards={sid3: catalog_shard_seed(sid3, records={"unmig_alt_key": rec_3.model_dump(mode="json")})})
    unmig_loaded = make_ei_v3_repository("pass5_alt_inline_unmig", db=db)._load_catalog_shards()
    assert set(unmig_loaded[sid3].records) == {rec_3.canonicalId}
    assert "unmig_alt_key" not in unmig_loaded[sid3].records and unmig_loaded[sid3].migratedToPerRecordDocs is False


def test_pass6_lookup_catalog_redirects_and_migrate_match_by_doc_id_when_get_all_reordered(monkeypatch):
    db, repo = seed_catalog_case("pass6_reordered_get_all")
    key_a, key_b = "moviebox:p6_key_a", "moviebox:p6_key_b"
    repo._catalog_redirect_doc(db, key_b).set({"redirectTo": "imdb:tt8000099", "canonicalId": "imdb:tt8000099"})

    orig_get_all = db.get_all
    monkeypatch.setattr(db, "get_all", lambda refs: list(reversed(list(orig_get_all(refs)))))

    redir_map, reads = repo._lookup_catalog_redirects(db, [key_a, key_b])
    assert reads == 2 and key_a not in redir_map and redir_map[key_b] == "imdb:tt8000099"

    rec = make_catalog_record("imdb:tt8000101", media_key="moviebox:p6_mig", title="Reordered Shard")
    real_sid = _shard_id_for_media_key(rec.canonicalId)
    repo._catalog_col(db).document(real_sid).set(catalog_shard_seed(real_sid, records={rec.canonicalId: rec.model_dump(mode="json")}))
    res = repo.migrate_legacy_catalog_shards()
    assert res["migratedShards"] == 1 and res["migratedRecords"] == 1
    migrated_doc = repo._catalog_record_doc(db, real_sid, rec.canonicalId).get()
    assert migrated_doc.exists is True and migrated_doc.to_dict()["title"] == "Reordered Shard"


def test_pass6_over_400_inline_keys_concurrent_redirect_gen_retries_and_excludes_alias(monkeypatch):
    prefix = "pass6_over400_redir"
    db, writer_a = seed_catalog_case(prefix)
    writer_b = make_ei_v3_repository(prefix, db=db)

    writer_a.upsert_catalog_records([make_catalog_record("moviebox:p6_meta_1", title="Meta Test")])
    meta_snap = writer_a._catalog_redirect_meta_doc(db).get()
    assert (meta_snap.to_dict() or {}).get("redirectGeneration", 0) == 0 if meta_snap.exists else True

    writer_a.upsert_catalog_records([make_catalog_record("imdb:tt8100001", media_key="moviebox:p6_meta_1", title="Meta Upgraded")])
    meta_snap_after = writer_a._catalog_redirect_meta_doc(db).get()
    assert meta_snap_after.exists is True and meta_snap_after.to_dict()["redirectGeneration"] == 1

    target_sid = _shard_id_for_media_key("imdb:tt8101000")
    same_shard_ids = pick_cids(target_sid, 8101000, 412)
    inline_ids, checked_late_alias, writer_b_id, extra_target_id = same_shard_ids[:410], same_shard_ids[409], same_shard_ids[410], same_shard_ids[411]

    inline_records = {cid: record_json(cid, media_key=f"moviebox:p6_bulk_{i}", title=f"Bulk Title {i}") for i, cid in enumerate(inline_ids)}
    writer_b._catalog_col(db).document(target_sid).set(
        catalog_shard_seed(target_sid, record_count=len(inline_ids), canonical_ids=list(inline_ids), records=inline_records)
    )

    orig_load_durable = writer_b._load_durable_catalog_shards_from_db
    load_calls = {"count": 0}

    def load_then_bump_once(*args, **kwargs):
        res = orig_load_durable(*args, **kwargs)
        load_calls["count"] += 1
        if load_calls["count"] == 1:
            writer_a._catalog_redirect_doc(db, checked_late_alias).set(catalog_redirect(checked_late_alias, extra_target_id))
            writer_a._catalog_redirect_meta_doc(db).set({"redirectGeneration": 2}, merge=False)
        return res

    monkeypatch.setattr(writer_b, "_load_durable_catalog_shards_from_db", load_then_bump_once)
    writer_b.upsert_catalog_records([make_catalog_record(writer_b_id, media_key="moviebox:p6_wb_new", title="Writer B New")])
    assert load_calls["count"] == 2

    manifest = writer_b._catalog_col(db).document(target_sid).get().to_dict()
    assert checked_late_alias not in manifest["records"] and checked_late_alias not in manifest["canonicalIds"]
    assert inline_ids[0] in manifest["records"] and writer_b_id in manifest["canonicalIds"]

    pool_ids = {r["canonicalId"] for r in writer_b._catalog_col(db).document("serving_pool").get().to_dict()["records"]}
    assert checked_late_alias not in pool_ids and writer_b_id in pool_ids

    ex_repo = make_ei_v3_repository("pass6_exhaust_retries", db=db)
    ex_repo._scoring_index, ex_repo._scoring_index_exp = [], 999999999.0
    ex_repo._catalog_cache_exp = ex_repo._serving_pool_cache_exp = 999999999.0
    orig_ex_load = ex_repo._load_durable_catalog_shards_from_db
    ex_calls = {"count": 0}

    def load_then_always_bump(*args, **kwargs):
        res = orig_ex_load(*args, **kwargs)
        ex_calls["count"] += 1
        ex_repo._catalog_redirect_meta_doc(db).set({"redirectGeneration": 100 + ex_calls["count"]}, merge=False)
        return res

    monkeypatch.setattr(ex_repo, "_load_durable_catalog_shards_from_db", load_then_always_bump)
    ex_repo.upsert_catalog_records([make_catalog_record(writer_b_id, media_key="moviebox:p6_ex", title="Exhaust Retry")])
    assert ex_calls["count"] == 3
    assert ex_repo._catalog_col(db).document(target_sid).get().exists is False
    assert ex_repo._catalog_col(db).document("serving_pool").get().exists is False
    assert ex_repo._catalog_cache_exp == 0.0 and ex_repo._serving_pool_cache_exp == 0.0
    assert ex_repo._scoring_index is None and ex_repo._scoring_index_exp == 0.0


def test_pass6_self_redirecting_mediakey_revalidated_in_tx_before_publish(monkeypatch):
    prefix = "pass6_self_redir_reval"
    sid = _shard_id_for_media_key("imdb:tt8200001")
    self_cid, keep_cid, writer_b_cid = pick_cids(sid, 8200001, 3)

    self_rec = make_catalog_record(self_cid, media_key="moviebox:p6_self_mk", title="Initially Self Redirected")
    keep_rec = make_catalog_record(keep_cid, media_key="moviebox:p6_keep_mk", title="Unaffected Sibling")
    db, writer_a = seed_catalog_case(
        prefix,
        shards={
            sid: {
                "shardId": sid, "schemaVersion": 3, "version": 1, "migratedToPerRecordDocs": False,
                "recordCount": 2, "canonicalIds": [self_cid, keep_cid],
                "lookupIndex": {self_rec.mediaKey: self_cid, keep_rec.mediaKey: keep_cid},
                "records": {self_cid: self_rec.model_dump(mode="json"), keep_cid: keep_rec.model_dump(mode="json")},
            }
        },
        redirects={self_rec.mediaKey: self_cid},
    )
    writer_b = make_ei_v3_repository(prefix, db=db)

    orig_load = writer_b._load_durable_catalog_shards_from_db
    swapped = {"done": False}

    def load_then_retarget(*args, **kwargs):
        res = orig_load(*args, **kwargs)
        if not swapped["done"]:
            swapped["done"] = True
            writer_a._catalog_redirect_doc(db, self_rec.mediaKey).set(catalog_redirect(self_rec.mediaKey, "imdb:tt8299999"))
        return res

    monkeypatch.setattr(writer_b, "_load_durable_catalog_shards_from_db", load_then_retarget)
    writer_b.upsert_catalog_records([make_catalog_record(writer_b_cid, media_key="moviebox:p6_wb_self", title="Writer B")])
    assert swapped["done"] is True

    manifest = writer_b._catalog_col(db).document(sid).get().to_dict()
    assert self_cid not in manifest["records"] and self_cid not in manifest["canonicalIds"]
    assert manifest.get("lookupIndex", {}).get(self_rec.mediaKey) != self_cid
    assert keep_cid in manifest["records"] and manifest["recordCount"] == 2

    pool_ids = {r["canonicalId"] for r in writer_b._catalog_col(db).document("serving_pool").get().to_dict()["records"]}
    assert self_cid not in pool_ids and {keep_cid, writer_b_cid}.issubset(pool_ids)


def test_pass6_sqlite_hydration_rejects_or_follows_redirects_and_prefers_per_record():
    prefix = "pass6_sqlite_hydration"
    stale_redir_missing = make_catalog_record("moviebox:p6_redir_missing", title="Stale Redirected Missing Target")
    stale_cycle_a = make_catalog_record("moviebox:p6_cycle_a", title="Stale Cycle A")
    stale_chain_alias = make_catalog_record("moviebox:p6_chain_alias", title="Stale Chain Alias")
    fresh_chain_target = make_catalog_record("imdb:tt8300001", media_key="moviebox:p6_chain_alias", title="Fresh Chain Target")
    stale_inline_with_pr = make_catalog_record("imdb:tt8300002", media_key="moviebox:p6_mk_pr", title="Stale Inline With Per-Record")
    fresh_pr_same_mk = make_catalog_record("imdb:tt8300003", media_key="moviebox:p6_mk_pr", title="Fresh Per-Record Same MediaKey")
    stale_mk_redir = make_catalog_record("imdb:tt8300004", media_key="moviebox:p6_mk_redir", title="Stale Inline Redirected MediaKey")
    sid = _shard_id_for_media_key(stale_redir_missing.canonicalId)

    db, _seed = seed_catalog_case(
        prefix,
        shards={
            sid: catalog_shard_seed(
                sid,
                records={
                    stale_redir_missing.canonicalId: stale_redir_missing.model_dump(mode="json"),
                    stale_cycle_a.canonicalId: stale_cycle_a.model_dump(mode="json"),
                    stale_chain_alias.canonicalId: stale_chain_alias.model_dump(mode="json"),
                    "alt_raw_key_pr": stale_inline_with_pr.model_dump(mode="json"),
                    stale_mk_redir.canonicalId: stale_mk_redir.model_dump(mode="json"),
                },
            )
        },
        record_docs=[
            (_shard_id_for_media_key(fresh_chain_target.canonicalId), fresh_chain_target.canonicalId, fresh_chain_target.model_dump(mode="json")),
            (_shard_id_for_media_key(fresh_pr_same_mk.canonicalId), fresh_pr_same_mk.canonicalId, fresh_pr_same_mk.model_dump(mode="json")),
        ],
        redirects={
            stale_redir_missing.canonicalId: "imdb:tt8399999",
            stale_cycle_a.canonicalId: "moviebox:p6_cycle_b",
            "moviebox:p6_cycle_b": stale_cycle_a.canonicalId,
            stale_chain_alias.canonicalId: "moviebox:p6_chain_mid",
            "moviebox:p6_chain_mid": fresh_chain_target.canonicalId,
            stale_mk_redir.mediaKey: "imdb:tt8388888",
        },
    )

    hydrator = make_ei_v3_repository(prefix, db=db)
    out = hydrator.get_catalog_records_by_ids([
        stale_redir_missing.canonicalId, stale_cycle_a.canonicalId, stale_chain_alias.canonicalId,
        "alt_raw_key_pr", stale_inline_with_pr.canonicalId, stale_mk_redir.canonicalId,
    ])
    for rejected in (stale_redir_missing.canonicalId, stale_cycle_a.canonicalId, stale_mk_redir.canonicalId):
        assert rejected not in out and rejected not in hydrator._point_record_cache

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

    db = make_sqlite_client(str(tmp_path / "pass6_read_tx.db"))
    try:
        prefix = "pass6_wal_snapshot"
        rec_a = make_catalog_record("imdb:tt8400001", media_key="moviebox:p6_wal_a", title="Inline Before Mig")
        sid = _shard_id_for_media_key(rec_a.canonicalId)
        _, seed = seed_catalog_case(prefix, db=db, shards={sid: catalog_shard_seed(sid, records={rec_a.canonicalId: rec_a.model_dump(mode="json")})})

        orig_read_tx = db.sql_read_tx
        tx_entries, concurrent_migrated = {"count": 0}, {"done": False}

        class _SnapshotSpyConn:
            def __init__(self, inner):
                self._inner = inner

            def execute(self, sql, params=()):
                res = self._inner.execute(sql, params)
                if not concurrent_migrated["done"] and "FROM lb_docs" in sql:
                    concurrent_migrated["done"] = True
                    rec_b = rec_a.model_copy(update={"title": "Migrated Concurrently"})
                    seed._catalog_record_doc(db, sid, rec_b.canonicalId).set(rec_b.model_dump(mode="json"))
                    seed._catalog_col(db).document(sid).set(
                        catalog_shard_seed(sid, version=2, migrated=True, record_count=1, canonical_ids=[rec_b.canonicalId], records={})
                    )
                return res

        @contextmanager
        def spy_read_tx():
            tx_entries["count"] += 1
            with orig_read_tx() as conn:
                yield _SnapshotSpyConn(conn)

        monkeypatch.setattr(db, "sql_read_tx", spy_read_tx)

        idx = make_ei_v3_repository(prefix, db=db).get_catalog_scoring_index()
        assert tx_entries["count"] == 1 and concurrent_migrated["done"] is True
        assert idx is not None and [e.canonicalId for e in idx] == [rec_a.canonicalId] and idx[0].title == "Inline Before Mig"

        tx_entries["count"], concurrent_migrated["done"] = 0, False
        seed._catalog_record_doc(db, sid, rec_a.canonicalId).delete()
        seed._catalog_col(db).document(sid).set(catalog_shard_seed(sid, version=3, records={rec_a.canonicalId: rec_a.model_dump(mode="json")}))

        hydrated = make_ei_v3_repository(prefix, db=db).get_catalog_records_by_ids([rec_a.canonicalId])
        assert tx_entries["count"] == 1 and concurrent_migrated["done"] is True
        assert hydrated[rec_a.canonicalId].title == "Inline Before Mig"
    finally:
        db.close()


def test_pass6_per_record_raw_doc_id_deduplicates_inline_entries_across_loaders():
    prefix = "pass6_raw_doc_id_dedup"
    inline_stale = make_catalog_record("imdb:tt8500001", media_key="moviebox:p6_raw_old", title="Stale Inline Under Shared Raw ID")
    per_record_fresh = make_catalog_record("imdb:tt8500002", media_key="moviebox:p6_raw_new", title="Fresh Per-Record With Different Payload IDs")
    raw_doc_id = "legacy_shared_raw_doc_id"
    sid = _shard_id_for_media_key(per_record_fresh.canonicalId)

    db, seed = seed_catalog_case(prefix, shards={sid: catalog_shard_seed(sid, records={raw_doc_id: inline_stale.model_dump(mode="json")})})
    seed._catalog_records_col(db, sid).document(raw_doc_id).set(per_record_fresh.model_dump(mode="json"))

    assert EiV3Repository._filter_remaining_inline_records({raw_doc_id: inline_stale.model_dump(mode="json")}, migrated_cids={raw_doc_id}, removed_cids=set()) == {}

    reader_shards = make_ei_v3_repository(prefix, db=db)
    loaded = reader_shards._load_catalog_shards()
    assert list(loaded[sid].records) == [per_record_fresh.canonicalId]
    assert loaded[sid].records[per_record_fresh.canonicalId].title == "Fresh Per-Record With Different Payload IDs"
    assert loaded[sid].migratedToPerRecordDocs is True

    pr_cids_out: Dict[str, Any] = {}
    durable, _ = reader_shards._load_durable_catalog_shards_from_db(db, [sid], per_record_cids_out=pr_cids_out)
    assert list(durable[sid].records) == [per_record_fresh.canonicalId]
    assert durable[sid].migratedToPerRecordDocs is True and raw_doc_id in pr_cids_out[sid]

    idx = make_ei_v3_repository(prefix, db=db).get_catalog_scoring_index()
    assert idx is not None and [e.canonicalId for e in idx] == [per_record_fresh.canonicalId]
    assert idx[0].title == "Fresh Per-Record With Different Payload IDs"

    hydrator = make_ei_v3_repository(prefix, db=db)
    hydrated = hydrator.get_catalog_records_by_ids([raw_doc_id, inline_stale.canonicalId])
    for k in (raw_doc_id, inline_stale.canonicalId):
        assert hydrated[k].canonicalId == per_record_fresh.canonicalId
        assert hydrated[k].title == "Fresh Per-Record With Different Payload IDs"
    assert inline_stale.canonicalId not in hydrator._point_record_cache


def test_pass7_pool_tx_aborts_and_retries_on_redirect_gen_change_and_exhaustion_invalidates_caches(monkeypatch):
    prefix = "pass7_pool_redir_guard"
    sid = _shard_id_for_media_key("imdb:tt9100001")
    alias_cid, keep_cid, new_cid, target_cid = pick_cids(sid, 9100001, 4)
    db, writer_a = seed_catalog_case(
        prefix,
        shards={
            sid: catalog_shard_seed(
                sid,
                records={
                    alias_cid: record_json(alias_cid, media_key="moviebox:p7_alias", title="Soon Retired"),
                    keep_cid: record_json(keep_cid, media_key="moviebox:p7_keep", title="Keep Me"),
                },
            )
        },
    )
    writer_b = make_ei_v3_repository(prefix, db=db)

    orig_build_pool = writer_b._build_serving_pool_payload
    build_calls = {"count": 0}

    def build_then_bump_once(shards_map):
        res = orig_build_pool(shards_map)
        build_calls["count"] += 1
        if build_calls["count"] == 1:
            writer_a._catalog_redirect_doc(db, alias_cid).set(catalog_redirect(alias_cid, target_cid))
            writer_a._catalog_redirect_meta_doc(db).set({"redirectGeneration": 1}, merge=False)
        return res

    monkeypatch.setattr(writer_b, "_build_serving_pool_payload", build_then_bump_once)
    writer_b.upsert_catalog_records([make_catalog_record(new_cid, media_key="moviebox:p7_new", title="New Rec")])
    assert build_calls["count"] == 2

    manifest = writer_b._catalog_col(db).document(sid).get().to_dict()
    assert alias_cid not in manifest["records"] and alias_cid not in manifest["canonicalIds"] and manifest["publishGeneration"] == 2
    pool = writer_b._catalog_col(db).document("serving_pool").get().to_dict()
    pool_ids = {r["canonicalId"] for r in pool["records"]}
    assert alias_cid not in pool_ids and {keep_cid, new_cid}.issubset(pool_ids) and pool["publishGeneration"] == 2

    ex_repo = make_ei_v3_repository("pass7_pool_exhaust", db=db)
    ex_repo._scoring_index, ex_repo._scoring_index_exp = [], 999999999.0
    ex_repo._catalog_cache_exp = ex_repo._serving_pool_cache_exp = 999999999.0
    orig_ex_build = ex_repo._build_serving_pool_payload
    ex_calls = {"count": 0}

    def build_then_always_bump(shards_map):
        res = orig_ex_build(shards_map)
        ex_calls["count"] += 1
        ex_repo._catalog_redirect_meta_doc(db).set({"redirectGeneration": 50 + ex_calls["count"]}, merge=False)
        return res

    monkeypatch.setattr(ex_repo, "_build_serving_pool_payload", build_then_always_bump)
    ex_repo.upsert_catalog_records([make_catalog_record(new_cid, media_key="moviebox:p7_ex", title="Ex Rec")])
    assert ex_calls["count"] == 3 and ex_repo._catalog_col(db).document("serving_pool").get().exists is False
    assert ex_repo._catalog_cache_exp == 0.0 and ex_repo._serving_pool_cache_exp == 0.0
    assert ex_repo._scoring_index is None and ex_repo._scoring_index_exp == 0.0


def test_pass7_retry_bumps_publish_generation_and_rewrites_already_published_shard_manifest(monkeypatch):
    prefix = "pass7_retry_rewrites_shard_a"
    sid_a, sid_b = "shard_00", "shard_01"
    a_alias, a_new, a_target = pick_cids(sid_a, 9200001, 3)
    b_new = pick_cids(sid_b, 9200001, 1)[0]
    db, writer_a = seed_catalog_case(
        prefix,
        shards={sid_a: catalog_shard_seed(sid_a, records={a_alias: record_json(a_alias, media_key="moviebox:p7_a_alias", title="Shard A Alias")})},
    )
    writer_b = make_ei_v3_repository(prefix, db=db)

    orig_run_db_tx = writer_b._run_db_tx
    injected, shard_a_gens = {"done": False}, []

    def spy_run_db_tx(db_arg, fb_arg, fn):
        res = orig_run_db_tx(db_arg, fb_arg, fn)
        snap_a = writer_b._catalog_col(db).document(sid_a).get()
        if snap_a.exists:
            g_a = int((snap_a.to_dict() or {}).get("publishGeneration") or 0)
            if g_a > 0 and (not shard_a_gens or shard_a_gens[-1] != g_a):
                shard_a_gens.append(g_a)
                if not injected["done"]:
                    injected["done"] = True
                    assert a_alias in (snap_a.to_dict() or {}).get("records", {})
                    writer_a._catalog_redirect_doc(db, a_alias).set(catalog_redirect(a_alias, a_target))
                    writer_a._catalog_redirect_meta_doc(db).set({"redirectGeneration": 1}, merge=False)
        return res

    monkeypatch.setattr(writer_b, "_run_db_tx", spy_run_db_tx)
    writer_b.upsert_catalog_records([
        make_catalog_record(a_new, media_key="moviebox:p7_a_new", title="Shard A New"),
        make_catalog_record(b_new, media_key="moviebox:p7_b_new", title="Shard B New"),
    ])
    assert injected["done"] is True and len(shard_a_gens) == 2 and shard_a_gens[1] > shard_a_gens[0]

    manifest_a = writer_b._catalog_col(db).document(sid_a).get().to_dict()
    assert a_alias not in manifest_a["records"] and a_alias not in manifest_a["canonicalIds"]
    assert a_new in manifest_a["canonicalIds"] and manifest_a["publishGeneration"] == shard_a_gens[1]

    pool_ids = {r["canonicalId"] for r in writer_b._catalog_col(db).document("serving_pool").get().to_dict()["records"]}
    assert a_alias not in pool_ids and {a_new, b_new}.issubset(pool_ids)


def test_pass7_sqlite_hydration_follows_redirect_to_inline_only_target_and_rejects_stale_chains():
    prefix = "pass7_inline_target"
    inline_target = make_catalog_record("imdb:tt9300001", media_key="moviebox:p7_inline_tgt", title="Valid Inline Only Target")
    stale_inline_target = make_catalog_record("imdb:tt9300002", media_key="moviebox:p7_stale_tgt_mk", title="Inline Target With Redirected MediaKey")
    cycle_inline_target = make_catalog_record("imdb:tt9300003", media_key="moviebox:p7_cycle_tgt_mk", title="Cycled Inline Target")
    sid = _shard_id_for_media_key(inline_target.canonicalId)

    db, _seed = seed_catalog_case(
        prefix,
        shards={
            sid: catalog_shard_seed(
                sid,
                records={
                    inline_target.canonicalId: inline_target.model_dump(mode="json"),
                    stale_inline_target.canonicalId: stale_inline_target.model_dump(mode="json"),
                    cycle_inline_target.canonicalId: cycle_inline_target.model_dump(mode="json"),
                },
            )
        },
        redirects={
            "moviebox:p7_req_a": inline_target.canonicalId,
            "moviebox:p7_req_c": stale_inline_target.canonicalId,
            stale_inline_target.mediaKey: "imdb:tt9399999",
            "moviebox:p7_req_e": cycle_inline_target.canonicalId,
            cycle_inline_target.canonicalId: "moviebox:p7_req_e",
        },
    )

    hydrator = make_ei_v3_repository(prefix, db=db)
    out = hydrator.get_catalog_records_by_ids(["moviebox:p7_req_a", "moviebox:p7_req_c", "moviebox:p7_req_e"])
    assert out["moviebox:p7_req_a"].canonicalId == inline_target.canonicalId
    assert out["moviebox:p7_req_a"].title == "Valid Inline Only Target"
    assert "moviebox:p7_req_a" not in hydrator._point_record_cache and inline_target.canonicalId in hydrator._point_record_cache
    assert "moviebox:p7_req_c" not in out and "moviebox:p7_req_e" not in out


def test_pass7_sqlite_hydration_does_not_cache_redirected_inline_alias_key():
    prefix = "pass7_no_cache_redir_alias"
    alias_key = "moviebox:p7_alias_key"
    rec_b = make_catalog_record("imdb:tt9400001", media_key="moviebox:p7_b_mk", title="Target B")
    rec_c = make_catalog_record("imdb:tt9400002", media_key="moviebox:p7_c_mk", title="Retargeted C")
    sid_b = _shard_id_for_media_key(rec_b.canonicalId)
    db, seed = seed_catalog_case(
        prefix,
        shards={sid_b: catalog_shard_seed(sid_b, records={alias_key: rec_b.model_dump(mode="json")})},
        redirects={alias_key: rec_b.canonicalId},
    )

    hydrator = make_ei_v3_repository(prefix, db=db)
    first = hydrator.get_catalog_records_by_ids([alias_key])
    assert first[alias_key].canonicalId == rec_b.canonicalId and first[alias_key].title == "Target B"
    assert alias_key not in hydrator._point_record_cache and rec_b.canonicalId in hydrator._point_record_cache

    seed._catalog_record_doc(db, _shard_id_for_media_key(rec_c.canonicalId), rec_c.canonicalId).set(rec_c.model_dump(mode="json"))
    seed._catalog_redirect_doc(db, alias_key).set(catalog_redirect(alias_key, rec_c.canonicalId))
    second = hydrator.get_catalog_records_by_ids([alias_key])
    assert second[alias_key].canonicalId == rec_c.canonicalId and second[alias_key].title == "Retargeted C"
    assert alias_key not in hydrator._point_record_cache


def test_pass7_sqlite_hydration_rejects_cycle_and_missing_redirect_despite_matching_per_record_doc():
    prefix = "pass7_cycle_missing_vs_pr"
    inline_cycle = make_catalog_record("moviebox:p7_cyc_a", media_key="moviebox:p7_cyc_shared_mk", title="Inline Cycled A")
    pr_matching_cycle_mk = make_catalog_record("imdb:tt9500001", media_key="moviebox:p7_cyc_shared_mk", title="Per-Record Sharing Cycle MediaKey")
    inline_missing_redir = make_catalog_record("moviebox:p7_miss_c", media_key="moviebox:p7_miss_shared_mk", title="Inline Missing Redir C")
    pr_matching_miss_mk = make_catalog_record("imdb:tt9500002", media_key="moviebox:p7_miss_shared_mk", title="Per-Record Sharing Missing MediaKey")
    sid = _shard_id_for_media_key(inline_cycle.canonicalId)

    db, _seed = seed_catalog_case(
        prefix,
        shards={
            sid: catalog_shard_seed(
                sid,
                records={
                    inline_cycle.canonicalId: inline_cycle.model_dump(mode="json"),
                    inline_missing_redir.canonicalId: inline_missing_redir.model_dump(mode="json"),
                },
            )
        },
        record_docs=[
            (_shard_id_for_media_key(pr_matching_cycle_mk.canonicalId), pr_matching_cycle_mk.canonicalId, pr_matching_cycle_mk.model_dump(mode="json")),
            (_shard_id_for_media_key(pr_matching_miss_mk.canonicalId), pr_matching_miss_mk.canonicalId, pr_matching_miss_mk.model_dump(mode="json")),
        ],
        redirects={
            inline_cycle.canonicalId: "moviebox:p7_cyc_b",
            "moviebox:p7_cyc_b": inline_cycle.canonicalId,
            inline_missing_redir.canonicalId: "imdb:tt9599999",
        },
    )

    hydrator = make_ei_v3_repository(prefix, db=db)
    out = hydrator.get_catalog_records_by_ids([inline_cycle.canonicalId, inline_missing_redir.canonicalId])
    for cid in (inline_cycle.canonicalId, inline_missing_redir.canonicalId):
        assert cid not in out and cid not in hydrator._point_record_cache


def test_pass8_sqlite_hydration_prefers_redirect_over_stale_per_record_doc():
    """Finding 1: per-record doc A alongside redirect A -> B returns B (not A) and never caches A; A -> missing omits A."""
    prefix = "pass8_redir_over_pr"
    rec_a = make_catalog_record("moviebox:p8_stale_a", title="Stale Per-Record A")
    rec_b = make_catalog_record("imdb:tt9600001", media_key="moviebox:p8_b_mk", title="Canonical Per-Record B")
    rec_c = make_catalog_record("moviebox:p8_stale_c", title="Stale Per-Record C With Missing Target")
    db, _seed = seed_catalog_case(
        prefix,
        record_docs=[
            (_shard_id_for_media_key(r.canonicalId), r.canonicalId, r.model_dump(mode="json"))
            for r in (rec_a, rec_b, rec_c)
        ],
        redirects={rec_a.canonicalId: rec_b.canonicalId, rec_c.canonicalId: "imdb:tt9699999"},
    )

    hydrator = make_ei_v3_repository(prefix, db=db)
    out = hydrator.get_catalog_records_by_ids([rec_a.canonicalId, rec_c.canonicalId])
    assert out[rec_a.canonicalId].canonicalId == rec_b.canonicalId and out[rec_a.canonicalId].title == "Canonical Per-Record B"
    assert rec_a.canonicalId not in hydrator._point_record_cache and rec_b.canonicalId in hydrator._point_record_cache
    assert rec_c.canonicalId not in out and rec_c.canonicalId not in hydrator._point_record_cache


def test_pass8_migrate_legacy_catalog_shards_skips_redirected_inline_aliases():
    """Finding 1: migrate_legacy_catalog_shards must not write per-record docs for already-redirected inline aliases."""
    rec_redirected = make_catalog_record("moviebox:p8_mig_old", title="Redirected Alias Old")
    rec_key_redirected = make_catalog_record("imdb:tt9600100", media_key="moviebox:p8_mig_b_mk", title="Entry Under Redirected Key")
    rec_keep = make_catalog_record("imdb:tt9600101", media_key="moviebox:p8_mig_keep", title="Active Non-Redirected Record")
    sid = _shard_id_for_media_key(rec_redirected.canonicalId)

    db, repo = seed_catalog_case(
        "pass8_migrate_redir_skip",
        shards={
            sid: catalog_shard_seed(
                sid,
                records={
                    rec_redirected.canonicalId: rec_redirected.model_dump(mode="json"),
                    "moviebox:p8_mig_old_key2": rec_key_redirected.model_dump(mode="json"),
                    rec_keep.canonicalId: rec_keep.model_dump(mode="json"),
                },
            )
        },
        redirects={
            rec_redirected.canonicalId: "imdb:tt9600199",
            "moviebox:p8_mig_old_key2": rec_key_redirected.canonicalId,
        },
    )

    res = repo.migrate_legacy_catalog_shards()
    assert res["migratedShards"] == 1 and res["migratedRecords"] == 2
    assert repo._catalog_record_doc(db, sid, rec_redirected.canonicalId).get().exists is False
    assert repo._catalog_record_doc(db, sid, "moviebox:p8_mig_old_key2").get().exists is False
    rescued_doc = repo._catalog_record_doc(db, _shard_id_for_media_key(rec_key_redirected.canonicalId), rec_key_redirected.canonicalId).get()
    assert rescued_doc.exists is True and rescued_doc.to_dict()["title"] == "Entry Under Redirected Key"
    kept_doc = repo._catalog_record_doc(db, sid, rec_keep.canonicalId).get()
    assert kept_doc.exists is True and kept_doc.to_dict()["title"] == "Active Non-Redirected Record"


def test_pass8_sqlite_hydration_rejects_redirect_chain_exceeding_16_hops():
    """Finding 2: 17-hop chain A0 -> ... -> A17 rejects A0 cleanly instead of returning/caching A16."""
    prefix = "pass8_hop_cap_17"
    nodes = [f"moviebox:p8_hop_{i}" for i in range(18)]
    db, _seed = seed_catalog_case(
        prefix,
        record_docs=[
            (_shard_id_for_media_key(nodes[16]), nodes[16], record_json(nodes[16], media_key=nodes[16], title="Intermediate Record A16")),
            (_shard_id_for_media_key(nodes[17]), nodes[17], record_json(nodes[17], media_key=nodes[17], title="Terminal Record A17")),
        ],
        redirects={nodes[i]: nodes[i + 1] for i in range(17)},
    )

    hydrator = make_ei_v3_repository(prefix, db=db)
    out = hydrator.get_catalog_records_by_ids([nodes[0]])
    assert nodes[0] not in out
    for k in (nodes[0], nodes[16], nodes[17]):
        assert k not in hydrator._point_record_cache

    out_16 = hydrator.get_catalog_records_by_ids([nodes[1]])
    assert out_16[nodes[1]].canonicalId == nodes[17] and out_16[nodes[1]].title == "Terminal Record A17"
    assert nodes[1] not in hydrator._point_record_cache and nodes[17] in hydrator._point_record_cache


def test_pass9_migrate_rescues_alias_keyed_record_targeting_own_canonical_id():
    """Pass 9 Finding 1: Inline entry keyed by alias with canonicalId==target and alias->target survives migration."""
    prefix = "pass9_mig_rescue"
    alias_key, target_cid = "moviebox:p9_alias_only", "imdb:tt9700100"
    sid = _shard_id_for_media_key(target_cid)
    db, repo = seed_catalog_case(
        prefix,
        shards={sid: catalog_shard_seed(sid, records={alias_key: record_json(target_cid, media_key="moviebox:p9_target_mk", title="Only Copy Under Alias Key")})},
        redirects={alias_key: target_cid},
    )

    res = repo.migrate_legacy_catalog_shards()
    assert res["migratedShards"] == 1 and res["migratedRecords"] == 1
    assert repo._catalog_record_doc(db, sid, alias_key).get().exists is False
    target_doc = repo._catalog_record_doc(db, sid, target_cid).get()
    assert target_doc.exists is True and target_doc.to_dict()["title"] == "Only Copy Under Alias Key"

    manifest = repo._catalog_col(db).document(sid).get().to_dict()
    assert manifest["records"] == {} and manifest["migratedToPerRecordDocs"] is True
    assert manifest["recordCount"] == 1 and manifest["canonicalIds"] == [target_cid]
    assert manifest["lookupIndex"].get("moviebox:p9_target_mk") == target_cid

    reader = make_ei_v3_repository(prefix, db=db)
    got = reader.get_catalog_records_by_ids([target_cid, alias_key])
    assert got[target_cid].canonicalId == target_cid and got[alias_key].canonicalId == target_cid
    assert got[target_cid].title == "Only Copy Under Alias Key"
    assert alias_key not in reader._point_record_cache and target_cid in reader._point_record_cache


def test_pass9_migrate_skips_model_entry_redirected_by_canonical_id_or_media_key():
    """Pass 9 Finding 3: Migration skips CatalogRecordV3 entries when canonicalId or mediaKey redirects elsewhere."""
    rec_cid_redir = make_catalog_record("moviebox:p9_old_cid", media_key="moviebox:p9_old_cid_mk", title="Redirected By CanonicalId")
    rec_mk_redir = make_catalog_record("moviebox:p9_old_mk_cid", media_key="moviebox:p9_old_mk", title="Redirected By MediaKey")
    rec_keep = make_catalog_record("imdb:tt9700201", media_key="moviebox:p9_keep_mk", title="Live Canonical Record")
    sid = _shard_id_for_media_key(rec_keep.canonicalId)

    db, repo = seed_catalog_case(
        "pass9_mig_model_redir",
        shards={
            sid: catalog_shard_seed(
                sid,
                records={
                    "different-key-cid": rec_cid_redir.model_dump(mode="json"),
                    "different-key-mk": rec_mk_redir.model_dump(mode="json"),
                    rec_keep.canonicalId: rec_keep.model_dump(mode="json"),
                },
            )
        },
        redirects={rec_cid_redir.canonicalId: "imdb:tt9700299", rec_mk_redir.mediaKey: "imdb:tt9700298"},
    )

    res = repo.migrate_legacy_catalog_shards()
    assert res["migratedShards"] == 1 and res["migratedRecords"] == 1
    for absent in ("different-key-cid", "different-key-mk", rec_cid_redir.canonicalId, rec_mk_redir.canonicalId):
        assert repo._catalog_record_doc(db, sid, absent).get().exists is False
    assert repo._catalog_record_doc(db, sid, rec_keep.canonicalId).get().exists is True

    manifest = repo._catalog_col(db).document(sid).get().to_dict()
    assert manifest["recordCount"] == 1 and manifest["canonicalIds"] == [rec_keep.canonicalId]
    assert "different-key-cid" not in manifest["lookupIndex"].values()
    assert "different-key-mk" not in manifest["lookupIndex"].values()


def test_pass9_sqlite_hydration_validates_replacement_per_record_doc_chain():
    """Pass 9 Finding 2: doc x(cid=a), a->b, doc b(cid=c), c->missing rejects x without caching x or c."""
    prefix = "pass9_hydration_chain"
    db, seed = seed_catalog_case(
        prefix,
        record_docs=[
            (_shard_id_for_media_key("moviebox:p9_h_x"), "moviebox:p9_h_x", record_json("moviebox:p9_h_a", title="Stale Doc X With Canonical A")),
            (_shard_id_for_media_key("moviebox:p9_h_b"), "moviebox:p9_h_b", record_json("moviebox:p9_h_c", title="Stale Doc B With Canonical C")),
        ],
        redirects={"moviebox:p9_h_a": "moviebox:p9_h_b", "moviebox:p9_h_c": "moviebox:p9_h_missing"},
    )

    hydrator = make_ei_v3_repository(prefix, db=db)
    out = hydrator.get_catalog_records_by_ids(["moviebox:p9_h_x"])
    assert "moviebox:p9_h_x" not in out and "moviebox:p9_h_c" not in out
    for k in ("moviebox:p9_h_x", "moviebox:p9_h_a", "moviebox:p9_h_b", "moviebox:p9_h_c"):
        assert k not in hydrator._point_record_cache

    seed._catalog_record_doc(db, _shard_id_for_media_key("moviebox:p9_h_missing"), "moviebox:p9_h_missing").set(
        record_json("moviebox:p9_h_missing", title="Terminal Canonical D")
    )
    out_ok = hydrator.get_catalog_records_by_ids(["moviebox:p9_h_x"])
    assert out_ok["moviebox:p9_h_x"].canonicalId == "moviebox:p9_h_missing"
    assert out_ok["moviebox:p9_h_x"].title == "Terminal Canonical D"
    for k in ("moviebox:p9_h_x", "moviebox:p9_h_a", "moviebox:p9_h_b", "moviebox:p9_h_c"):
        assert k not in hydrator._point_record_cache
    assert "moviebox:p9_h_missing" in hydrator._point_record_cache


def test_pass9_tx_upsert_and_stream_outcome_abort_on_17_hop_redirect_chain():
    """Pass 9 Finding 4: 17-hop chain A0->...->A17 aborts upsert and playback outcome without writing A16."""
    prefix = "pass9_tx_hop17"
    nodes = [f"moviebox:p9_tx_{i}" for i in range(18)]
    db, writer = seed_catalog_case(
        prefix,
        record_docs=[
            (_shard_id_for_media_key(nodes[16]), nodes[16], record_json(nodes[16], media_key=nodes[16], providerId="moviebox", titleId="p9_tx_16", title="Intermediate A16", providers=mb_providers("p9_tx_16", media_key=nodes[16]))),
            (_shard_id_for_media_key(nodes[17]), nodes[17], record_json(nodes[17], media_key=nodes[17], providerId="moviebox", titleId="p9_tx_17", title="Terminal A17", providers=mb_providers("p9_tx_17", media_key=nodes[17]))),
        ],
        redirects={nodes[i]: nodes[i + 1] for i in range(17)},
    )
    stale = make_ei_v3_repository(prefix, db=db)

    stale_a0 = make_catalog_record(
        nodes[0], media_key=nodes[0], providerId="moviebox", titleId="p9_tx_0",
        title="Stale A0", synopsis="Should Not Land On A16", providers=mb_providers("p9_tx_0", media_key=nodes[0]),
    )
    with stale._lock:
        sid0 = _shard_id_for_media_key(nodes[0])
        stale._catalog_shards[sid0] = CatalogShardV3(shardId=sid0, records={nodes[0]: stale_a0})
        stale._rebuild_catalog_indexes_locked()
        stale._catalog_cache_exp = float("inf")

    assert writer.upsert_catalog_records([stale_a0]) == 0
    assert writer._catalog_record_doc(db, _shard_id_for_media_key(nodes[0]), nodes[0]).get().exists is False
    a16_after_upsert = writer._catalog_record_doc(db, _shard_id_for_media_key(nodes[16]), nodes[16]).get().to_dict()
    assert a16_after_upsert["synopsis"] != "Should Not Land On A16" and a16_after_upsert["title"] == "Intermediate A16"
    assert writer._catalog_redirect_doc(db, nodes[0]).get().to_dict()["redirectTo"] == nodes[1]

    assert stale.record_provider_stream_outcome("moviebox", "p9_tx_0", playable=True) is None
    a16_after_outcome = writer._catalog_record_doc(db, _shard_id_for_media_key(nodes[16]), nodes[16]).get().to_dict()
    assert a16_after_outcome["providers"]["moviebox"]["streamStatus"] == "UNKNOWN"
    assert a16_after_outcome["providers"]["moviebox"].get("lastPlaybackSuccessAtMs", 0) == 0
    assert writer._catalog_redirect_doc(db, nodes[0]).get().to_dict()["redirectTo"] == nodes[1]

    with db.transaction() as tx:
        tgt_17, _, ok_17 = writer._follow_catalog_redirect_in_tx(db, tx, nodes[0])
        tgt_16, _, ok_16 = writer._follow_catalog_redirect_in_tx(db, tx, nodes[1])
    assert (ok_17, tgt_17, ok_16, tgt_16) == (False, nodes[16], True, nodes[17])


def test_pass10_migrate_preserves_existing_newer_per_record_doc_and_rebuilds_manifest_from_durable():
    """Pass 10 Finding 1: Migration uses transactional create-if-absent and never overwrites newer per-record docs."""
    cid = "imdb:tt9800101"
    sid = _shard_id_for_media_key(cid)
    fresh_cid = pick_cids(sid, 9800102, 1)[0]
    older_inline = record_json(cid, media_key="moviebox:p10_old_mk", providerId="moviebox", titleId="p10_old_mk", title="Older Inline Copy", providers=mb_providers("p10_old_mk"))
    newer_durable = record_json(cid, media_key="moviebox:p10_new_mk", providerId="moviebox", titleId="p10_new_mk", title="Newer Durable Copy", providers=mb_providers("p10_new_mk", stream_status="PLAYABLE"))

    db, repo = seed_catalog_case(
        "pass10_mig_preserve",
        shards={sid: catalog_shard_seed(sid, records={cid: older_inline, fresh_cid: record_json(fresh_cid, media_key="moviebox:p10_fresh_mk", title="Fresh Inline To Create")})},
        record_docs=[(sid, cid, newer_durable)],
        serving_pool={"records": [older_inline], "publishGeneration": 0},
    )

    res = repo.migrate_legacy_catalog_shards()
    assert res["migratedShards"] == 1 and res["migratedRecords"] == 1

    stored = repo._catalog_record_doc(db, sid, cid).get().to_dict()
    assert stored["title"] == "Newer Durable Copy" and stored["mediaKey"] == "moviebox:p10_new_mk"
    assert stored["providers"]["moviebox"]["streamStatus"] == "PLAYABLE"
    assert repo._catalog_record_doc(db, sid, fresh_cid).get().exists is True

    manifest = repo._catalog_col(db).document(sid).get().to_dict()
    assert manifest["records"] == {} and manifest["migratedToPerRecordDocs"] is True
    assert manifest["recordCount"] == 2 and set(manifest["canonicalIds"]) == {cid, fresh_cid}
    assert manifest["lookupIndex"].get("moviebox:p10_new_mk") == cid and "moviebox:p10_old_mk" not in manifest["lookupIndex"]

    pool_by_id = {r["canonicalId"]: r for r in repo._catalog_col(db).document("serving_pool").get().to_dict()["records"]}
    assert pool_by_id[cid]["title"] == "Newer Durable Copy" and fresh_cid in pool_by_id


def test_pass10_migrate_cross_shard_rescue_updates_dest_manifest_lookup_and_serving_pool():
    """Pass 10 Finding 2: Cross-shard rescue updates destination manifest, provider-key lookup, and serving_pool."""
    prefix = "pass10_mig_xshard"
    src_sid, dest_sid = "shard_00", "shard_01"
    src_alias = next(f"moviebox:p10_xsrc_{n}" for n in range(9802000, 9802500) if _shard_id_for_media_key(f"moviebox:p10_xsrc_{n}") == src_sid)
    dest_cid, unmig_dest_cid = pick_cids(dest_sid, 9800201, 2)

    rescued_rec = record_json(dest_cid, media_key="moviebox:p10_xdest_mk", providerId="moviebox", titleId="p10_xdest_mk", title="Cross-Shard Rescued Title", providers=mb_providers("p10_xdest_mk", stream_status="PLAYABLE"))
    unmig_dest_rec = record_json(unmig_dest_cid, media_key="moviebox:p10_dest_unmig", providerId="moviebox", titleId="p10_dest_unmig", title="Unmigrated Dest Inline Record")

    db, repo = seed_catalog_case(
        prefix,
        shards={
            src_sid: catalog_shard_seed(src_sid, records={src_alias: rescued_rec}),
            dest_sid: catalog_shard_seed(dest_sid, records={unmig_dest_cid: unmig_dest_rec}),
        },
        redirects={src_alias: dest_cid},
        serving_pool={"records": [], "publishGeneration": 0},
    )

    res = repo.migrate_legacy_catalog_shards(max_shards=1)
    assert res["migratedShards"] == 1 and res["migratedRecords"] == 1
    assert repo._catalog_record_doc(db, dest_sid, dest_cid).get().exists is True

    dest_manifest = repo._catalog_col(db).document(dest_sid).get().to_dict()
    assert dest_cid in dest_manifest["canonicalIds"] and dest_manifest["lookupIndex"].get("moviebox:p10_xdest_mk") == dest_cid
    assert unmig_dest_cid in dest_manifest["records"] and unmig_dest_cid in dest_manifest["canonicalIds"]
    assert dest_manifest["migratedToPerRecordDocs"] is False and dest_manifest["recordCount"] == 2

    reader = make_ei_v3_repository(prefix, db=db)
    resolved = reader.resolve_catalog_record("moviebox:p10_xdest_mk")
    assert resolved is not None and resolved.canonicalId == dest_cid and resolved.title == "Cross-Shard Rescued Title"
    assert dest_cid in {r.canonicalId for r in reader.get_catalog_serving_pool()}


def test_pass10_migrate_multihop_rescue_and_retains_cycle_or_over_hop_limit():
    """Pass 10 Finding 3: Multi-hop alias->mid->target rescues cleanly; cycles and >16 hops retain inline entries."""
    alias, mid, target = "moviebox:p10_mh_alias", "moviebox:p10_mh_mid", "imdb:tt9800301"
    cyc_a, cyc_b = "moviebox:p10_cyc_a", "moviebox:p10_cyc_b"
    hop_nodes = [f"moviebox:p10_overhop_{i}" for i in range(18)]
    sid = _shard_id_for_media_key(target)

    redirects = {alias: mid, mid: target, cyc_a: cyc_b, cyc_b: cyc_a}
    redirects.update({hop_nodes[i]: hop_nodes[i + 1] for i in range(17)})
    db, repo = seed_catalog_case(
        "pass10_mig_multihop",
        shards={
            sid: catalog_shard_seed(
                sid,
                records={
                    alias: record_json(target, media_key="moviebox:p10_mh_mk", title="Multi-Hop Rescued Title"),
                    cyc_a: record_json(cyc_a, media_key="moviebox:p10_cyc_mk", title="Cycled Inline Only Copy"),
                    hop_nodes[0]: record_json(hop_nodes[0], media_key="moviebox:p10_overhop_mk", title="Over-Hop Inline Only Copy"),
                },
            )
        },
        redirects=redirects,
    )

    res = repo.migrate_legacy_catalog_shards()
    assert res["migratedShards"] == 0 and res["migratedRecords"] == 1
    assert repo._catalog_record_doc(db, sid, target).get().to_dict()["title"] == "Multi-Hop Rescued Title"
    for absent in (alias, cyc_a, hop_nodes[0]):
        assert repo._catalog_record_doc(db, sid, absent).get().exists is False

    manifest = repo._catalog_col(db).document(sid).get().to_dict()
    assert manifest["migratedToPerRecordDocs"] is False
    assert cyc_a in manifest["records"] and hop_nodes[0] in manifest["records"] and alias not in manifest["records"]


def test_pass10_sqlite_hydration_validates_per_record_media_key_redirects_and_conflicts():
    """Pass 10 Finding 4: Per-record docs with redirected/cycled/conflicting mediaKey are rejected and not cached."""
    prefix = "pass10_pr_mk_redir"
    rec_a = make_catalog_record("imdb:tt9800401", media_key="moviebox:p10_mk_a", title="Stale Doc With Redirected MediaKey")
    rec_b = make_catalog_record("imdb:tt9800402", media_key="moviebox:p10_mk_b", title="Conflicting Redirect Targets")
    rec_c = make_catalog_record("imdb:tt9800403", media_key="moviebox:p10_mk_c", title="Valid Upgraded Record")
    db, seed = seed_catalog_case(
        prefix,
        record_docs=[(_shard_id_for_media_key(r.canonicalId), r.canonicalId, r.model_dump(mode="json")) for r in (rec_a, rec_b, rec_c)],
        redirects={
            rec_a.mediaKey: "imdb:tt9800499",
            rec_b.canonicalId: "imdb:tt9800481",
            rec_b.mediaKey: "imdb:tt9800482",
            rec_c.mediaKey: rec_c.canonicalId,
        },
    )

    hydrator = make_ei_v3_repository(prefix, db=db)
    out = hydrator.get_catalog_records_by_ids([rec_a.canonicalId, rec_b.canonicalId, rec_c.canonicalId])
    for rejected in (rec_a, rec_b):
        assert rejected.canonicalId not in out
        assert rejected.canonicalId not in hydrator._point_record_cache and rejected.mediaKey not in hydrator._point_record_cache
    assert out[rec_c.canonicalId].title == "Valid Upgraded Record" and rec_c.canonicalId in hydrator._point_record_cache

    rec_target = make_catalog_record("imdb:tt9800499", media_key="moviebox:p10_mk_target", title="Canonical Redirect Target")
    seed._catalog_record_doc(db, _shard_id_for_media_key(rec_target.canonicalId), rec_target.canonicalId).set(rec_target.model_dump(mode="json"))
    out_resolved = hydrator.get_catalog_records_by_ids([rec_a.canonicalId])
    assert out_resolved[rec_a.canonicalId].canonicalId == rec_target.canonicalId
    assert rec_a.canonicalId not in hydrator._point_record_cache and rec_target.canonicalId in hydrator._point_record_cache


def test_pass10_inline_fallback_verifies_shared_media_key_per_record_redirect():
    """Pass 10 Finding 5: Inline record x sharing mediaKey with redirected per-record doc y->z does not return/cache y."""
    prefix = "pass10_inline_shared_mk"
    shared_mk = "moviebox:p10_shared_mk"
    rec_x_inline = make_catalog_record("moviebox:p10_inline_x", media_key=shared_mk, title="Inline Record X")
    rec_y_pr = make_catalog_record("imdb:tt9800501", media_key=shared_mk, title="Redirected Per-Record Doc Y")
    sid_x = _shard_id_for_media_key(rec_x_inline.canonicalId)

    db, seed = seed_catalog_case(
        prefix,
        shards={sid_x: catalog_shard_seed(sid_x, records={rec_x_inline.canonicalId: rec_x_inline.model_dump(mode="json")})},
        record_docs=[(_shard_id_for_media_key(rec_y_pr.canonicalId), rec_y_pr.canonicalId, rec_y_pr.model_dump(mode="json"))],
        redirects={rec_y_pr.canonicalId: "imdb:tt9800599"},
    )

    hydrator = make_ei_v3_repository(prefix, db=db)
    out = hydrator.get_catalog_records_by_ids([rec_x_inline.canonicalId])
    assert rec_x_inline.canonicalId not in out and rec_y_pr.canonicalId not in out
    for k in (rec_y_pr.canonicalId, rec_x_inline.canonicalId, shared_mk):
        assert k not in hydrator._point_record_cache

    rec_z = make_catalog_record("imdb:tt9800599", media_key="moviebox:p10_z_mk", title="Terminal Canonical Z")
    seed._catalog_record_doc(db, _shard_id_for_media_key(rec_z.canonicalId), rec_z.canonicalId).set(rec_z.model_dump(mode="json"))
    out_z = hydrator.get_catalog_records_by_ids([rec_x_inline.canonicalId])
    assert out_z[rec_x_inline.canonicalId].canonicalId == rec_z.canonicalId
    assert rec_y_pr.canonicalId not in hydrator._point_record_cache and rec_z.canonicalId in hydrator._point_record_cache


@pytest.mark.parametrize("bump_gen", [True, False])
def test_pass11_migrate_aborts_on_concurrent_redirect_gen_bump_and_direct_redirect(monkeypatch, bump_gen):
    """Pass 11 Finding 1: Concurrent redirect (with or without redirectGeneration bump) never recreates old doc."""
    old_cid, new_cid = "imdb:tt9910001", "imdb:tt9910002"
    sid_old, sid_new = _shard_id_for_media_key(old_cid), _shard_id_for_media_key(new_cid)
    rec_old = record_json(old_cid, media_key="moviebox:p11_old_mk", title="Old Redirected Title")
    rec_new = record_json(new_cid, media_key="moviebox:p11_new_mk", title="Canonical Target Title")

    db, repo = seed_catalog_case(
        f"pass11_redir_{bump_gen}",
        shards={sid_old: catalog_shard_seed(sid_old, records={old_cid: rec_old})},
        record_docs=[(sid_new, new_cid, rec_new)],
        serving_pool={"records": [rec_new], "publishGeneration": 0} if bump_gen else None,
    )

    orig_resolve = repo._resolve_catalog_redirect_chains
    injected = {"done": False}

    def resolve_then_redirect(db_arg, start_ids, *, max_hops=16):
        out = orig_resolve(db_arg, start_ids, max_hops=max_hops)
        if not injected["done"]:
            injected["done"] = True
            repo._catalog_redirect_doc(db_arg, old_cid).set(catalog_redirect(old_cid, new_cid))
            if bump_gen:
                repo._catalog_redirect_meta_doc(db_arg).set({"redirectGeneration": 1})
                repo._catalog_record_doc(db_arg, sid_old, old_cid).delete()
        return out

    monkeypatch.setattr(repo, "_resolve_catalog_redirect_chains", resolve_then_redirect)
    res = repo.migrate_legacy_catalog_shards()
    assert injected["done"] is True and res["migratedShards"] == 1 and res["migratedRecords"] == 0
    assert repo._catalog_record_doc(db, sid_old, old_cid).get().exists is False
    manifest = repo._catalog_col(db).document(sid_old).get().to_dict()
    assert manifest["migratedToPerRecordDocs"] is True and old_cid not in manifest["canonicalIds"]
    if bump_gen:
        assert manifest["records"] == {}
        assert old_cid not in {r["canonicalId"] for r in repo._catalog_col(db).document("serving_pool").get().to_dict()["records"]}

    if not bump_gen:
        return
    # Subcase C: Concurrent redirectGeneration bump mid-serving_pool rebuild retries and omits deleted old doc.
    keep_cid, drop_cid = "imdb:tt9910010", "imdb:tt9910011"
    sid_keep, sid_drop = _shard_id_for_media_key(keep_cid), _shard_id_for_media_key(drop_cid)
    db_c, repo_c = seed_catalog_case(
        "pass11_pool_redir",
        shards={sid_keep: catalog_shard_seed(sid_keep, records={keep_cid: record_json(keep_cid, media_key="moviebox:p11_keep_mk", title="Keep")})},
        record_docs=[(sid_drop, drop_cid, record_json(drop_cid, media_key="moviebox:p11_drop_mk", title="Drop"))],
        serving_pool={"records": [], "publishGeneration": 0},
    )
    orig_build_pool = repo_c._build_serving_pool_payload
    injected_c = {"done": False}

    def build_pool_then_bump(shards):
        res_p = orig_build_pool(shards)
        if not injected_c["done"]:
            injected_c["done"] = True
            repo_c._catalog_record_doc(db_c, sid_drop, drop_cid).delete()
            repo_c._catalog_redirect_doc(db_c, drop_cid).set(catalog_redirect(drop_cid, keep_cid))
            repo_c._catalog_redirect_meta_doc(db_c).set({"redirectGeneration": 1})
        return res_p

    monkeypatch.setattr(repo_c, "_build_serving_pool_payload", build_pool_then_bump)
    repo_c.migrate_legacy_catalog_shards()
    assert injected_c["done"] is True
    pool_ids_c = {r["canonicalId"] for r in repo_c._catalog_col(db_c).document("serving_pool").get().to_dict()["records"]}
    assert keep_cid in pool_ids_c and drop_cid not in pool_ids_c


def test_pass11_migrate_preserves_concurrent_inline_updates_and_deletes(monkeypatch):
    """Pass 11 Finding 2: Concurrent updates to existing inline keys are retried or preserved, never discarded."""
    # Subcase A: Migratable entry updated concurrently between snapshot and manifest write -> retried & newer persisted.
    cid = "imdb:tt9910101"
    sid = _shard_id_for_media_key(cid)
    db_a, repo_a = seed_catalog_case(
        "pass11_inline_mig",
        shards={sid: catalog_shard_seed(sid, records={cid: record_json(cid, media_key="moviebox:p11_in_mk", title="Title V1")})},
    )
    rec_v2 = record_json(cid, media_key="moviebox:p11_in_mk", title="Title V2 Newer")

    def _mutate_a(db_arg, _fb, _fn, _n):
        sref = repo_a._catalog_col(db_arg).document(sid)
        sdata = sref.get().to_dict()
        sdata["records"][cid] = rec_v2
        sref.set(sdata, merge=False)

    st_a = intercept_tx_once(monkeypatch, repo_a, "_tx_update_manifest", _mutate_a)
    res_a = repo_a.migrate_legacy_catalog_shards()
    assert st_a["done"] is True and res_a["migratedShards"] == 1 and res_a["migratedRecords"] == 1
    assert repo_a._catalog_record_doc(db_a, sid, cid).get().to_dict()["title"] == "Title V2 Newer"
    manifest_a = repo_a._catalog_col(db_a).document(sid).get().to_dict()
    assert manifest_a["migratedToPerRecordDocs"] is True and manifest_a["records"] == {}

    # Subcase B: Unresolved retained entry updated concurrently -> newer retained value kept, deleted retained not resurrected.
    cyc_a, cyc_b, del_a, del_b, norm_cid = "moviebox:p11_cyc_a", "moviebox:p11_cyc_b", "moviebox:p11_del_a", "moviebox:p11_del_b", "imdb:tt9910102"
    sid_b = _shard_id_for_media_key(norm_cid)
    db_b, repo_b = seed_catalog_case(
        "pass11_inline_ret",
        shards={
            sid_b: catalog_shard_seed(
                sid_b,
                records={
                    cyc_a: record_json(cyc_a, media_key="moviebox:p11_cycmk", title="Cycle V1"),
                    del_a: record_json(del_a, media_key="moviebox:p11_delmk", title="Deleted Cycle"),
                    norm_cid: record_json(norm_cid, media_key="moviebox:p11_normmk", title="Normal"),
                },
            )
        },
        redirects={cyc_a: cyc_b, cyc_b: cyc_a, del_a: del_b, del_b: del_a},
    )
    rec_cyc_v2 = record_json(cyc_a, media_key="moviebox:p11_cycmk", title="Cycle V2 Newer")

    def _mutate_b(db_arg, _fb, _fn, _n):
        sref = repo_b._catalog_col(db_arg).document(sid_b)
        sdata = sref.get().to_dict()
        sdata["records"][cyc_a] = rec_cyc_v2
        sdata["records"].pop(del_a, None)
        sref.set(sdata, merge=False)

    st_b = intercept_tx_once(monkeypatch, repo_b, "_tx_update_manifest", _mutate_b)
    res_b = repo_b.migrate_legacy_catalog_shards()
    assert st_b["done"] is True and res_b["migratedShards"] == 0
    manifest_b = repo_b._catalog_col(db_b).document(sid_b).get().to_dict()
    assert manifest_b["migratedToPerRecordDocs"] is False and manifest_b["records"][cyc_a]["title"] == "Cycle V2 Newer"
    assert del_a not in manifest_b["records"] and norm_cid not in manifest_b["records"]

    # Subcase C: Concurrent updates persist on every attempt (exhaustion) -> preserve live entry verbatim, flag False.
    cid_c = "imdb:tt9910103"
    sid_c = _shard_id_for_media_key(cid_c)
    rec_c0 = make_catalog_record(cid_c, media_key="moviebox:p11_cmk", title="Title 0")
    db_c, repo_c = seed_catalog_case(
        "pass11_inline_exhaust",
        shards={sid_c: catalog_shard_seed(sid_c, records={cid_c: rec_c0.model_dump(mode="json")})},
    )

    def _mutate_c(db_arg, _fb, _fn, n):
        sref = repo_c._catalog_col(db_arg).document(sid_c)
        sdata = sref.get().to_dict()
        sdata["records"][cid_c] = rec_c0.model_copy(update={"title": f"Title Live {n}"}).model_dump(mode="json")
        sref.set(sdata, merge=False)

    st_c = intercept_tx(monkeypatch, repo_c, "_tx_update_manifest", _mutate_c)
    res_c = repo_c.migrate_legacy_catalog_shards()
    assert st_c["count"] == 5 and res_c["migratedShards"] == 0 and res_c["migratedRecords"] == 0
    manifest_c = repo_c._catalog_col(db_c).document(sid_c).get().to_dict()
    assert manifest_c["migratedToPerRecordDocs"] is False and manifest_c["records"][cid_c]["title"] == "Title Live 5"
    assert repo_c._catalog_record_doc(db_c, sid_c, cid_c).get().exists is False


def test_pass11_migrate_skips_unresolved_shards_without_starving_later_shards():
    """Pass 11 Finding 3: Unresolved shards do not consume max_shards slots or starve later shards."""
    from ei.v3_routes import post_admin_catalog_migrate_v3
    import ei.v3_routes as v3_routes

    def _seed_shards():
        cyc_a, cyc_b = "moviebox:p11_s0_cyc_a", "moviebox:p11_s0_cyc_b"
        cid_1 = pick_catalog_id_for_shard("shard_01", 9921000)
        cid_2 = pick_catalog_id_for_shard("shard_02", 9922000)
        db, repo = seed_catalog_case(
            "pass11_no_starve",
            shards={
                "shard_00": catalog_shard_seed("shard_00", records={cyc_a: record_json(cyc_a, media_key="moviebox:p11_s0_mk", title="Cycle Only")}),
                "shard_01": catalog_shard_seed("shard_01", records={cid_1: record_json(cid_1, media_key="moviebox:p11_s1_mk", title="Shard 1 Title")}),
                "shard_02": catalog_shard_seed("shard_02", records={cid_2: record_json(cid_2, media_key="moviebox:p11_s2_mk", title="Shard 2 Title")}),
            },
            redirects={cyc_a: cyc_b, cyc_b: cyc_a},
        )
        return db, repo, cyc_a, cid_1, cid_2

    db_nc, repo_nc, cyc_a, cid_1, cid_2 = _seed_shards()
    r1 = repo_nc.migrate_legacy_catalog_shards(max_shards=1)
    assert (r1["migratedShards"], r1["migratedRecords"], r1["unresolvedShards"], r1["nextCursor"], r1["hasMore"]) == (1, 1, ["shard_00"], "shard_01", True)
    assert repo_nc._catalog_record_doc(db_nc, "shard_01", cid_1).get().exists is True
    assert repo_nc._catalog_record_doc(db_nc, "shard_02", cid_2).get().exists is False

    r2 = repo_nc.migrate_legacy_catalog_shards(max_shards=1)
    assert (r2["migratedShards"], r2["migratedRecords"], r2["unresolvedShards"], r2["nextCursor"], r2["hasMore"]) == (1, 1, ["shard_00"], None, False)
    assert repo_nc._catalog_record_doc(db_nc, "shard_02", cid_2).get().exists is True
    assert cyc_a in repo_nc._catalog_col(db_nc).document("shard_00").get().to_dict()["records"]

    db_c, repo_c, _, cid_1c, cid_2c = _seed_shards()
    c1 = repo_c.migrate_legacy_catalog_shards(max_shards=1)
    assert (c1["unresolvedShards"], c1["nextCursor"], c1["hasMore"]) == (["shard_00"], "shard_01", True)
    c2 = repo_c.migrate_legacy_catalog_shards(max_shards=1, start_after_shard=c1["nextCursor"])
    assert (c2["migratedShards"], c2["migratedRecords"], c2["unresolvedShards"], c2["nextCursor"], c2["hasMore"]) == (1, 1, [], None, False)
    assert repo_c._catalog_record_doc(db_c, "shard_01", cid_1c).get().exists is True
    assert repo_c._catalog_record_doc(db_c, "shard_02", cid_2c).get().exists is True

    db_r, repo_r, _, cid_1r, cid_2r = _seed_shards()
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
    # Subcase A: Persistent inline updates exhaust retries -> stale migration doc rolled back
    cid_a = "imdb:tt9920001"
    sid_a = _shard_id_for_media_key(cid_a)
    rec_a0 = make_catalog_record(cid_a, media_key="moviebox:p12_a_mk", title="Title 0")
    db_a, repo_a = seed_catalog_case(
        "pass12_exhaust", shards={sid_a: catalog_shard_seed(sid_a, records={cid_a: rec_a0.model_dump(mode="json")})}
    )

    def _mutate_a(db, _fb, _fn, n):
        sref = repo_a._catalog_col(db).document(sid_a)
        sdata = sref.get().to_dict()
        sdata["records"][cid_a] = rec_a0.model_copy(update={"title": f"Title Live {n}"}).model_dump(mode="json")
        sref.set(sdata, merge=False)

    st_a = intercept_tx(monkeypatch, repo_a, "_tx_update_manifest", _mutate_a)
    res_a1 = repo_a.migrate_legacy_catalog_shards()
    assert st_a["count"] == 5
    assert res_a1["migratedShards"] == 0 and res_a1["migratedRecords"] == 0
    assert repo_a._catalog_record_doc(db_a, sid_a, cid_a).get().exists is False
    loaded_after_exhaust, _ = repo_a._load_durable_catalog_shards_from_db(db_a, [sid_a])
    assert loaded_after_exhaust[sid_a].records[cid_a].title == "Title Live 5"
    assert loaded_after_exhaust[sid_a].migratedToPerRecordDocs is False

    # Subsequent migration call cleanly migrates the latest preserved inline value.
    monkeypatch.setattr(repo_a, "_run_db_tx", st_a["orig"])
    res_a2 = repo_a.migrate_legacy_catalog_shards()
    assert res_a2["migratedShards"] == 1 and res_a2["migratedRecords"] == 1
    assert repo_a._catalog_record_doc(db_a, sid_a, cid_a).get().to_dict()["title"] == "Title Live 5"
    manifest_a2 = repo_a._catalog_col(db_a).document(sid_a).get().to_dict()
    assert manifest_a2["migratedToPerRecordDocs"] is True and manifest_a2["records"] == {}

    # Subcase B/C: Matching _legacyMigrationMeta upgraded in place; authoritative or mismatched meta preserved.
    sid_b = "shard_02"
    cid_mig, cid_auth, cid_wrong_meta = (
        pick_catalog_id_for_shard(sid_b, 9920100),
        pick_catalog_id_for_shard(sid_b, 9920200),
        pick_catalog_id_for_shard(sid_b, 9920300),
    )
    db_b, repo_b = seed_catalog_case("pass12_meta_own")
    repo_b._catalog_record_doc(db_b, sid_b, cid_mig).set(
        legacy_meta_payload(repo_b, sid_b, cid_mig, cid_mig, media_key="moviebox:p12_mig", title="Crashed Old")
    )
    repo_b._catalog_record_doc(db_b, sid_b, cid_auth).set(
        record_json(cid_auth, media_key="moviebox:p12_auth", title="Authoritative Durable")
    )
    repo_b._catalog_record_doc(db_b, sid_b, cid_wrong_meta).set(
        legacy_meta_payload(repo_b, "shard_07", cid_wrong_meta, cid_wrong_meta, media_key="moviebox:p12_wm", title="Other Owner Durable")
    )
    repo_b._catalog_col(db_b).document(sid_b).set(
        catalog_shard_seed(
            sid_b,
            records={
                cid_mig: record_json(cid_mig, media_key="moviebox:p12_mig", title="Inline Newer"),
                cid_auth: record_json(cid_auth, media_key="moviebox:p12_auth", title="Stale Inline"),
                cid_wrong_meta: record_json(cid_wrong_meta, media_key="moviebox:p12_wm", title="Inline Attempt"),
            },
        )
    )

    res_b = repo_b.migrate_legacy_catalog_shards()
    assert res_b["migratedShards"] == 1 and res_b["migratedRecords"] == 0
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_mig).get().to_dict()["title"] == "Inline Newer"
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_auth).get().to_dict()["title"] == "Authoritative Durable"
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_wrong_meta).get().to_dict()["title"] == "Other Owner Durable"

    # Subcase D: Exhaustion with >100 rollback targets triggers chunked rollback + unresolvedShards.
    sid_d = "shard_03"
    many_cids = pick_cids(sid_d, 9930000, 105)
    many_recs = {c: record_json(c, media_key=f"moviebox:p12_ov_{i + 1}", title="Orig") for i, c in enumerate(many_cids)}
    db_d, repo_d = seed_catalog_case(
        "pass12_overflow",
        shards={sid_d: catalog_shard_seed(sid_d, record_count=len(many_cids), canonical_ids=list(many_cids), records=many_recs)},
    )

    def _mutate_all_105(db, _fb, _fn, n):
        sref = repo_d._catalog_col(db).document(sid_d)
        sdata = sref.get().to_dict()
        for k in many_cids:
            sdata["records"][k]["title"] = f"Live {n}"
        sref.set(sdata, merge=False)

    st_d = intercept_tx(monkeypatch, repo_d, "_tx_update_manifest", _mutate_all_105)
    res_d = repo_d.migrate_legacy_catalog_shards()
    assert st_d["count"] == 5 and sid_d in res_d["unresolvedShards"] and res_d["migratedRecords"] == 0
    assert all(not repo_d._catalog_record_doc(db_d, sid_d, k).get().exists for k in many_cids)


def test_pass12_concurrent_inline_deletion_not_resurrected(monkeypatch):
    """Pass 12 Finding 2: Concurrently deleted inline entries are never resurrected or orphaned."""
    # Subcase A: Deleted BEFORE _tx_create_if_absent -> chunk aborted with zero writes.
    sid_a = "shard_01"
    cid_a = pick_catalog_id_for_shard(sid_a, 9940000)
    db_a, repo_a = seed_catalog_case(
        "pass12_del_pre",
        shards={sid_a: catalog_shard_seed(sid_a, records={cid_a: record_json(cid_a, media_key="moviebox:p12_del_a", title="To Delete")})},
    )

    def _del_a(db, _fb, _fn, _n):
        sref = repo_a._catalog_col(db).document(sid_a)
        sdata = sref.get().to_dict()
        sdata["records"].pop(cid_a, None)
        sref.set(sdata, merge=False)

    inj_a = intercept_tx_once(monkeypatch, repo_a, "_tx_create_if_absent", _del_a)
    res_a = repo_a.migrate_legacy_catalog_shards()
    assert inj_a["done"] is True and res_a["migratedRecords"] == 0
    assert repo_a._catalog_record_doc(db_a, sid_a, cid_a).get().exists is False
    manifest_a = repo_a._catalog_col(db_a).document(sid_a).get().to_dict()
    assert cid_a not in manifest_a["records"] and cid_a not in manifest_a["canonicalIds"]

    # Subcase B: Deleted BETWEEN _tx_create_if_absent and _tx_update_manifest -> rolled back cleanly.
    sid_b = "shard_01"
    cid_b_del, cid_b_auth = pick_catalog_id_for_shard(sid_b, 9940100), pick_catalog_id_for_shard(sid_b, 9940200)
    rec_b_auth_json = record_json(cid_b_auth, media_key="moviebox:p12_auth_b", title="Auth Kept")
    db_b, repo_b = seed_catalog_case(
        "pass12_del_mid",
        record_docs=[(sid_b, cid_b_auth, rec_b_auth_json)],
        shards={
            sid_b: catalog_shard_seed(
                sid_b,
                records={
                    cid_b_del: record_json(cid_b_del, media_key="moviebox:p12_del_b", title="Deleted Mid"),
                    cid_b_auth: rec_b_auth_json,
                },
            )
        },
    )

    def _del_b(db, _fb, _fn, _n):
        sref = repo_b._catalog_col(db).document(sid_b)
        sdata = sref.get().to_dict()
        sdata["records"].pop(cid_b_del, None)
        sdata["records"].pop(cid_b_auth, None)
        sref.set(sdata, merge=False)

    inj_b = intercept_tx_once(monkeypatch, repo_b, "_tx_update_manifest", _del_b)
    res_b = repo_b.migrate_legacy_catalog_shards()
    assert inj_b["done"] is True and res_b["migratedRecords"] == 0
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_b_del).get().exists is False
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_b_auth).get().to_dict()["title"] == "Auth Kept"
    manifest_b = repo_b._catalog_col(db_b).document(sid_b).get().to_dict()
    assert manifest_b["migratedToPerRecordDocs"] is True
    assert cid_b_del not in manifest_b["canonicalIds"] and cid_b_auth in manifest_b["canonicalIds"]

    # Subcase C: Multi-chunk deletion race: chunk 1 writes doc A, chunk 2 detects deletion -> attempt 1 rolls back A.
    sid_c = "shard_04"
    cids_c = pick_cids(sid_c, 9941000, 52)
    recs_c = {c: record_json(c, media_key=f"moviebox:p12_chk_{i + 1}", title=f"Item {i + 1}") for i, c in enumerate(cids_c)}
    del_c = cids_c[0]
    db_c, repo_c = seed_catalog_case(
        "pass12_del_chunk",
        shards={sid_c: catalog_shard_seed(sid_c, record_count=len(cids_c), canonical_ids=list(cids_c), records=recs_c)},
    )

    def _del_between_chunks(db, _fb, _fn, n):
        if n == 2:
            sref = repo_c._catalog_col(db).document(sid_c)
            sdata = sref.get().to_dict()
            sdata["records"].pop(del_c, None)
            sdata["records"].pop(cids_c[-1], None)
            sref.set(sdata, merge=False)

    intercept_tx(monkeypatch, repo_c, "_tx_create_if_absent", _del_between_chunks)
    res_c = repo_c.migrate_legacy_catalog_shards()
    assert res_c["migratedShards"] == 1 and res_c["migratedRecords"] == len(cids_c) - 2
    assert repo_c._catalog_record_doc(db_c, sid_c, del_c).get().exists is False
    assert repo_c._catalog_record_doc(db_c, sid_c, cids_c[-1]).get().exists is False
    manifest_c = repo_c._catalog_col(db_c).document(sid_c).get().to_dict()
    assert del_c not in manifest_c["canonicalIds"] and cids_c[-1] not in manifest_c["canonicalIds"]

    # Subcase D: _rollback_orphaned_migration_docs refuses to delete if shardGenerations[sid] bumped.
    sid_d = "shard_05"
    cid_d = pick_catalog_id_for_shard(sid_d, 9942000)
    db_d, repo_d = seed_catalog_case(
        "pass12_rb_gen",
        shards={sid_d: catalog_shard_seed(sid_d, version=2, migrated=True, record_count=1, canonical_ids=[cid_d], records={})},
        publish_state={"generation": 2, "shardGenerations": {sid_d: 2}},
    )
    repo_d._catalog_record_doc(db_d, sid_d, cid_d).set(
        legacy_meta_payload(repo_d, sid_d, cid_d, cid_d, media_key="moviebox:p12_rbg", title="Protected")
    )
    d_cnt, d_tgts = repo_d._rollback_orphaned_migration_docs(
        db_d, None, True, sid_d, {cid_d: [(sid_d, cid_d)]}, [cid_d], expected_shard_pub_gen=1
    )
    assert d_cnt == 0 and d_tgts == set()
    assert repo_d._catalog_record_doc(db_d, sid_d, cid_d).get().exists is True


def test_pass12_dest_only_manifest_preserves_unverified_inline_entries():
    """Pass 12 Finding 3: Destination-only manifest rebuild preserves ALL live inline entries verbatim."""
    alias = "moviebox:p12_src_alias"
    src_sid = _shard_id_for_media_key(alias)
    target, dest_sid = pick_other_shard_cid(src_sid, 9950001)
    db, repo = seed_catalog_case(
        "pass12_dest_inline",
        redirects={alias: target},
        shards={
            src_sid: catalog_shard_seed(src_sid, records={alias: record_json(target, media_key="moviebox:p12_rescued_mk", title="Rescued From Src")}),
            dest_sid: catalog_shard_seed(
                dest_sid,
                records={
                    target: record_json(target, media_key="moviebox:p12_rescued_mk", title="Newer Dest Inline Match"),
                    "moviebox:p12_dest_other": record_json("moviebox:p12_dest_other", title="Other Dest Inline"),
                },
            ),
        },
    )

    # Migrate ONLY src_sid so dest_sid is rebuilt strictly as a destination-only shard.
    res = repo.migrate_legacy_catalog_shards(max_shards=1)
    assert res["migratedShards"] == 1
    assert repo._catalog_record_doc(db, dest_sid, target).get().exists is True
    dest_manifest = repo._catalog_col(db).document(dest_sid).get().to_dict()
    assert dest_manifest["migratedToPerRecordDocs"] is False
    assert dest_manifest["records"][target]["title"] == "Newer Dest Inline Match"
    assert dest_manifest["records"]["moviebox:p12_dest_other"]["title"] == "Other Dest Inline"


def test_pass12_publish_gen_captured_before_stream_and_retries_on_mismatch(monkeypatch):
    """Pass 12 Finding 4: Concurrent publish after streaming triggers publish_gen_mismatch retry across all 3 paths."""
    # Subcase A: Source manifest rebuild retries when shardGenerations[sid] bumps after stream.
    sid_a = "shard_01"
    cid_a, cid_a_new = pick_catalog_id_for_shard(sid_a, 9960000), pick_catalog_id_for_shard(sid_a, 9960100)
    db_a, repo_a = seed_catalog_case(
        "pass12_pub_src",
        shards={sid_a: catalog_shard_seed(sid_a, records={cid_a: record_json(cid_a, media_key="moviebox:p12_pa", title="A")})},
    )

    def _bump_a(db, _fb, _fn, _n):
        repo_a._catalog_record_doc(db, sid_a, cid_a_new).set(record_json(cid_a_new, media_key="moviebox:p12_pa_new", title="Concurrent Pub"))
        repo_a._global_meta_doc(db, "catalog_publish_state").set({"generation": 1, "shardGenerations": {sid_a: 1}})

    inj_a = intercept_tx_once(monkeypatch, repo_a, "_tx_update_manifest", _bump_a)
    res_a = repo_a.migrate_legacy_catalog_shards()
    assert inj_a["done"] is True and res_a["migratedShards"] == 1
    manifest_a = repo_a._catalog_col(db_a).document(sid_a).get().to_dict()
    assert cid_a_new in manifest_a["canonicalIds"] and manifest_a["publishGeneration"] == 2
    pub_a = repo_a._global_meta_doc(db_a, "catalog_publish_state").get().to_dict()
    assert pub_a["generation"] == 2 and pub_a["shardGenerations"][sid_a] == 2

    # Subcase B: Destination-only manifest rebuild retries on publish_gen_mismatch.
    alias_b = "moviebox:p12_pb_alias"
    src_sid_b = _shard_id_for_media_key(alias_b)
    target_b, dest_sid_b = pick_other_shard_cid(src_sid_b, 9961001)
    cid_b_extra = pick_catalog_id_for_shard(dest_sid_b, 9962100)
    db_b, repo_b = seed_catalog_case(
        "pass12_pub_dest",
        redirects={alias_b: target_b},
        shards={src_sid_b: catalog_shard_seed(src_sid_b, records={alias_b: record_json(target_b, media_key="moviebox:p12_pb", title="B")})},
    )

    def _bump_b(db, _fb, _fn, _n):
        repo_b._catalog_record_doc(db, dest_sid_b, cid_b_extra).set(record_json(cid_b_extra, media_key="moviebox:p12_pb_x", title="Dest Extra"))
        bump_publish_state(repo_b, db, shard_id=dest_sid_b)

    inj_b = intercept_tx_once(monkeypatch, repo_b, "_tx_update_dest_manifest", _bump_b)
    repo_b.migrate_legacy_catalog_shards()
    assert inj_b["done"] is True
    dest_manifest_b = repo_b._catalog_col(db_b).document(dest_sid_b).get().to_dict()
    assert {cid_b_extra, target_b}.issubset(dest_manifest_b["canonicalIds"])

    # Subcase C: serving_pool rebuild retries on publish_gen_mismatch and includes concurrent record.
    sid_c = "shard_06"
    cid_c, cid_c_new = pick_catalog_id_for_shard(sid_c, 9963000), pick_catalog_id_for_shard(sid_c, 9963100)
    db_c, repo_c = seed_catalog_case(
        "pass12_pub_pool",
        shards={sid_c: catalog_shard_seed(sid_c, records={cid_c: record_json(cid_c, media_key="moviebox:p12_pc", title="C")})},
        serving_pool={"records": [], "publishGeneration": 0},
    )

    def _bump_c(db, _fb, _fn, _n):
        repo_c._catalog_record_doc(db, sid_c, cid_c_new).set(record_json(cid_c_new, media_key="moviebox:p12_pc_new", title="Pool Concurrent"))
        bump_publish_state(repo_c, db, shard_id=sid_c)

    inj_c = intercept_tx_once(monkeypatch, repo_c, "_tx_pub_pool", _bump_c)
    repo_c.migrate_legacy_catalog_shards()
    assert inj_c["done"] is True
    pool_ids_c = {r["canonicalId"] for r in repo_c._catalog_col(db_c).document("serving_pool").get().to_dict()["records"]}
    assert {cid_c, cid_c_new}.issubset(pool_ids_c)


def test_pass12_batch_get_canonical_shard_order_and_non_tx_cand_keying(monkeypatch):
    """Pass 12 Finding 5: Out-of-order _batch_get responses preserve canonical shard order and doc-path keying."""
    sids_cids = {s: pick_catalog_id_for_shard(s, 9970000 + i * 500) for i, s in enumerate(("shard_00", "shard_01", "shard_02"))}
    db_a, repo_a = seed_catalog_case(
        "pass12_order",
        shards={
            s: catalog_shard_seed(s, records={c: record_json(c, media_key=f"moviebox:p12_ord_{s}", title=f"Title {s}")})
            for s, c in sids_cids.items()
        },
    )
    orig_batch_get = repo_a._batch_get
    monkeypatch.setattr(repo_a, "_batch_get", lambda db, refs: list(reversed(orig_batch_get(db, refs))))

    r1 = repo_a.migrate_legacy_catalog_shards(max_shards=1)
    assert r1["nextCursor"] == "shard_00" and r1["hasMore"] is True
    assert repo_a._catalog_record_doc(db_a, "shard_00", sids_cids["shard_00"]).get().exists is True
    assert repo_a._catalog_record_doc(db_a, "shard_01", sids_cids["shard_01"]).get().exists is False
    assert repo_a._catalog_record_doc(db_a, "shard_02", sids_cids["shard_02"]).get().exists is False

    r2 = repo_a.migrate_legacy_catalog_shards(max_shards=1, start_after_shard=r1["nextCursor"])
    assert r2["nextCursor"] == "shard_01" and r2["hasMore"] is True
    assert repo_a._catalog_record_doc(db_a, "shard_01", sids_cids["shard_01"]).get().exists is True
    assert repo_a._catalog_record_doc(db_a, "shard_02", sids_cids["shard_02"]).get().exists is False

    r3 = repo_a.migrate_legacy_catalog_shards(max_shards=1, start_after_shard=r2["nextCursor"])
    assert r3["nextCursor"] is None and r3["hasMore"] is False
    assert repo_a._catalog_record_doc(db_a, "shard_02", sids_cids["shard_02"]).get().exists is True

    # Subcase B: Non-tx fallback with out-of-order cand_snaps does NOT overwrite authoritative durable doc.
    sid_b = "shard_00"
    cid_b1, cid_b2 = pick_catalog_id_for_shard(sid_b, 9975000), pick_catalog_id_for_shard(sid_b, 9975500)
    db_b, repo_b = seed_catalog_case(
        "pass12_ntx_key",
        record_docs=[(sid_b, cid_b1, record_json(cid_b1, media_key="moviebox:p12_ntx_1", title="Auth B1"))],
        shards={
            sid_b: catalog_shard_seed(
                sid_b,
                records={
                    cid_b1: record_json(cid_b1, media_key="moviebox:p12_ntx_1", title="Stale Inline B1"),
                    cid_b2: record_json(cid_b2, media_key="moviebox:p12_ntx_2", title="New Inline B2"),
                },
            )
        },
    )
    orig_bg_b = repo_b._batch_get
    monkeypatch.setattr(repo_b, "_batch_get", lambda db, refs: list(reversed(orig_bg_b(db, refs))))
    monkeypatch.setattr(repo_b, "_require_db", lambda: NonTransactionalFirestore(db_b))
    res_b = repo_b.migrate_legacy_catalog_shards()
    assert res_b["migratedShards"] == 1 and res_b["migratedRecords"] == 1
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_b1).get().to_dict()["title"] == "Auth B1"
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_b2).get().to_dict()["title"] == "New Inline B2"


# ---------------------------------------------------------------------------
# Pass 13 Review Fixes (PR #16) Regression Tests
# ---------------------------------------------------------------------------


def test_pass13_payload_canon_blocks_overwrite_and_rollback_after_authoritative_merge():
    """Pass 13 Finding 1: Authoritative merge/update keeping _legacyMigrationMeta changes payloadCanon -> protected."""
    sid = "shard_02"
    cid_merged, cid_missing_fp, cid_untouched = (
        pick_catalog_id_for_shard(sid, 9980100),
        pick_catalog_id_for_shard(sid, 9980200),
        pick_catalog_id_for_shard(sid, 9980300),
    )
    db, repo = seed_catalog_case("pass13_payload_canon")

    merged_doc = legacy_meta_payload(repo, sid, cid_merged, cid_merged, media_key="moviebox:p13_m", title="Orig")
    merged_doc["title"] = "Authoritative Merged Title"
    missing_fp_doc = legacy_meta_payload(
        repo, sid, cid_missing_fp, cid_missing_fp, media_key="moviebox:p13_mfp", title="Legacy No FP", include_payload_canon=False
    )
    untouched_doc = legacy_meta_payload(repo, sid, cid_untouched, cid_untouched, media_key="moviebox:p13_u", title="Untouched Old")

    for cid, doc in ((cid_merged, merged_doc), (cid_missing_fp, missing_fp_doc), (cid_untouched, untouched_doc)):
        repo._catalog_record_doc(db, sid, cid).set(doc)

    assert repo._legacy_migration_meta_matches(merged_doc, sid, cid_merged) is None
    assert repo._legacy_migration_meta_matches(missing_fp_doc, sid, cid_missing_fp) is None
    empty_fp_doc = {**missing_fp_doc, "_legacyMigrationMeta": {**missing_fp_doc["_legacyMigrationMeta"], "payloadCanon": ""}}
    assert repo._legacy_migration_meta_matches(empty_fp_doc, sid, cid_missing_fp) is None
    assert repo._legacy_migration_meta_matches(untouched_doc, sid, cid_untouched) is not None

    repo._catalog_col(db).document(sid).set(
        catalog_shard_seed(
            sid,
            records={
                cid_merged: record_json(cid_merged, media_key="moviebox:p13_m", title="Stale Inline"),
                cid_missing_fp: record_json(cid_missing_fp, media_key="moviebox:p13_mfp", title="Inline Overwrite Attempt"),
                cid_untouched: record_json(cid_untouched, media_key="moviebox:p13_u", title="Untouched Upgraded"),
            },
        )
    )

    res = repo.migrate_legacy_catalog_shards()
    assert res["migratedShards"] == 1
    assert repo._catalog_record_doc(db, sid, cid_merged).get().to_dict()["title"] == "Authoritative Merged Title"
    assert repo._catalog_record_doc(db, sid, cid_missing_fp).get().to_dict()["title"] == "Legacy No FP"
    upgraded_u = repo._catalog_record_doc(db, sid, cid_untouched).get().to_dict()
    assert upgraded_u["title"] == "Untouched Upgraded"
    assert isinstance(upgraded_u["_legacyMigrationMeta"].get("payloadCanon"), str)
    assert repo._legacy_migration_meta_matches(upgraded_u, sid, cid_untouched) is not None

    # Rollback must also refuse to delete merged/missing-fp docs even when source inline keys vanish.
    repo._catalog_col(db).document(sid).set(catalog_shard_seed(sid, version=2, migrated=True, records={}))
    _pg, psgs = repo._read_catalog_publish_state(db)
    all_three = [cid_merged, cid_missing_fp, cid_untouched]
    del_n, del_tgts = repo._rollback_orphaned_migration_docs(
        db, None, True, sid, {c: [(sid, c)] for c in all_three}, all_three, psgs.get(sid, 0), changed_src_keys=all_three
    )
    assert del_n == 1 and del_tgts == {(sid, cid_untouched)}
    assert repo._catalog_record_doc(db, sid, cid_merged).get().exists is True
    assert repo._catalog_record_doc(db, sid, cid_missing_fp).get().exists is True
    assert repo._catalog_record_doc(db, sid, cid_untouched).get().exists is False


def test_pass13_final_exhaustion_rollback_on_inline_and_redirect_aborts(monkeypatch):
    """Pass 13 Finding 2: Final create/manifest exhaustion reconciles missing, changed, and redirected keys."""
    # Subcase A: inline_aborted on final create attempt rolls back changed inline doc so durable load sees latest inline.
    sid_a = "shard_03"
    cids_a = pick_cids(sid_a, 9981000, 52)
    cid_changed, cid_keep, cid_auth, cid_trigger = cids_a[0], cids_a[1], cids_a[2], cids_a[-1]
    recs_a = {c: record_json(c, media_key=f"moviebox:p13_ia_{i}", title=f"Old {i}") for i, c in enumerate(cids_a)}
    db_a, repo_a = seed_catalog_case(
        "pass13_inline_exhaust",
        record_docs=[(sid_a, cid_auth, record_json(cid_auth, media_key="moviebox:p13_ia_auth", title="Auth Preserved"))],
        shards={sid_a: catalog_shard_seed(sid_a, record_count=len(cids_a), canonical_ids=list(cids_a), records=recs_a)},
    )

    def _inline_abort_a(db, _fb, _fn, n):
        if n % 2 == 0:
            mref = repo_a._catalog_col(db).document(sid_a)
            mdata = mref.get().to_dict()
            if n == 10:
                mdata["records"][cid_changed]["title"] = "Latest Inline Title"
            mdata["records"][cid_trigger]["title"] = f"Trigger Rev {n}"
            mref.set(mdata)

    intercept_tx(monkeypatch, repo_a, "_tx_create_if_absent", _inline_abort_a)
    res_a = repo_a.migrate_legacy_catalog_shards()
    assert res_a["unresolvedShards"] == [sid_a] and res_a["retryable"] is True
    assert repo_a._catalog_record_doc(db_a, sid_a, cid_changed).get().exists is False
    assert repo_a._catalog_record_doc(db_a, sid_a, cid_keep).get().exists is True
    assert repo_a._catalog_record_doc(db_a, sid_a, cid_auth).get().to_dict()["title"] == "Auth Preserved"
    loaded_a, _ = repo_a._load_durable_catalog_shards_from_db(db_a)
    assert loaded_a[sid_a].records[cid_changed].title == "Latest Inline Title"

    # Subcase B: redirect_aborted on final create attempt rolls back changed AND redirected migration docs.
    sid_b = "shard_04"
    cids_b = pick_cids(sid_b, 9982000, 52)
    cid_b_chg, cid_b_red, cid_b_keep, cid_b_auth = cids_b[:4]
    recs_b = {c: record_json(c, media_key=f"moviebox:p13_rb_{i}", title=f"OldB {i}") for i, c in enumerate(cids_b)}
    db_b, repo_b = seed_catalog_case(
        "pass13_redir_exhaust",
        record_docs=[(sid_b, cid_b_auth, record_json(cid_b_auth, media_key="moviebox:p13_rb_auth", title="AuthB Preserved"))],
        shards={sid_b: catalog_shard_seed(sid_b, record_count=len(cids_b), canonical_ids=list(cids_b), records=recs_b)},
    )
    redir_gen_b = {"g": 0}

    def _redir_abort_b(db, _fb, _fn, n):
        if n % 2 == 0:
            if n == 10:
                mref = repo_b._catalog_col(db).document(sid_b)
                mdata = mref.get().to_dict()
                mdata["records"][cid_b_chg]["title"] = "Latest Inline B"
                mref.set(mdata)
                repo_b._catalog_redirect_doc(db, cid_b_red).set(catalog_redirect(cid_b_red, "imdb:tt9982999"))
            redir_gen_b["g"] += 1
            repo_b._catalog_redirect_meta_doc(db).set({"redirectGeneration": redir_gen_b["g"]})

    intercept_tx(monkeypatch, repo_b, "_tx_create_if_absent", _redir_abort_b)
    res_b = repo_b.migrate_legacy_catalog_shards()
    assert res_b["unresolvedShards"] == [sid_b]
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_b_chg).get().exists is False
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_b_red).get().exists is False
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_b_keep).get().exists is True
    assert repo_b._catalog_record_doc(db_b, sid_b, cid_b_auth).get().to_dict()["title"] == "AuthB Preserved"
    loaded_b, _ = repo_b._load_durable_catalog_shards_from_db(db_b)
    assert loaded_b[sid_b].records[cid_b_chg].title == "Latest Inline B"

    # Subcase C: _tx_update_manifest exhausting on publish_gen_mismatch reconciles changed docs too.
    sid_c = "shard_05"
    cid_c_chg = pick_catalog_id_for_shard(sid_c, 9983000)
    db_c, repo_c = seed_catalog_case(
        "pass13_manifest_exhaust",
        shards={sid_c: catalog_shard_seed(sid_c, records={cid_c_chg: record_json(cid_c_chg, media_key="moviebox:p13_mc", title="OldC")})},
    )

    def _pub_mismatch_c(db, _fb, _fn, n):
        if n == 5:
            mref = repo_c._catalog_col(db).document(sid_c)
            mdata = mref.get().to_dict()
            mdata["records"][cid_c_chg]["title"] = "Latest Inline C"
            mref.set(mdata)
        repo_c._global_meta_doc(db, "catalog_publish_state").set({"generation": n, "shardGenerations": {sid_c: n}})

    intercept_tx(monkeypatch, repo_c, "_tx_update_manifest", _pub_mismatch_c)
    res_c = repo_c.migrate_legacy_catalog_shards()
    assert res_c["unresolvedShards"] == [sid_c]
    assert repo_c._catalog_record_doc(db_c, sid_c, cid_c_chg).get().exists is False
    loaded_c, _ = repo_c._load_durable_catalog_shards_from_db(db_c)
    assert loaded_c[sid_c].records[cid_c_chg].title == "Latest Inline C"


def test_pass13_serving_pool_exhaustion_retryable_and_repair_on_rerun(monkeypatch):
    """Pass 13 Finding 3: serving_pool exhaustion reports retryable failure; rerun repairs even with 0 shards left."""
    from ei import v3_routes
    from ei.v3_routes import post_admin_catalog_migrate_v3

    alias = "moviebox:p13_pool_alias"
    src_sid = _shard_id_for_media_key(alias)
    target, _dest_sid = pick_other_shard_cid(src_sid, 9984001)
    db, repo = seed_catalog_case(
        "pass13_pool_retry",
        redirects={alias: target},
        shards={src_sid: catalog_shard_seed(src_sid, records={alias: record_json(target, media_key="moviebox:p13_pool_mk", title="Rescued Pool Title")})},
        serving_pool={"records": [], "publishGeneration": 0},
    )

    fail_pool = {"active": True}

    def _always_conflict_pool(db_, _fb, _fn, _n):
        if fail_pool["active"]:
            bump_publish_state(repo, db_, serving_pool_needed=True)

    intercept_tx(monkeypatch, repo, "_tx_pub_pool", _always_conflict_pool)

    r1 = repo.migrate_legacy_catalog_shards()
    assert r1["migratedShards"] == 1 and r1["servingPoolUpdated"] is False
    assert r1["servingPoolRebuildFailed"] is True and r1["hasMore"] is True and r1["retryable"] is True
    assert repo._global_meta_doc(db, "catalog_publish_state").get().to_dict().get("servingPoolRebuildNeeded") is True
    assert repo._catalog_col(db).document("serving_pool").get().to_dict()["records"] == []

    # Second run (0 shards need migration, even past final shard cursor!) repairs serving_pool.
    fail_pool["active"] = False
    r2 = repo.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert r2["migratedShards"] == 0 and r2["migratedRecords"] == 0
    assert r2["servingPoolUpdated"] is True and r2["servingPoolRebuildFailed"] is False
    assert r2["hasMore"] is False and r2["retryable"] is False
    assert repo._global_meta_doc(db, "catalog_publish_state").get().to_dict().get("servingPoolRebuildNeeded") is False
    assert target in {r["canonicalId"] for r in repo._catalog_col(db).document("serving_pool").get().to_dict()["records"]}

    # Route forwards rebuildServingPool=True even when 0 shards need migration and flag is False.
    monkeypatch.setattr(v3_routes, "get_ei_v3_repository", lambda: repo)
    r3 = post_admin_catalog_migrate_v3(maxShards=1, startAfterShard=None, rebuildServingPool=True, _=None)
    assert r3["migratedShards"] == 0 and r3["servingPoolUpdated"] is True
    assert r3["servingPoolRebuildFailed"] is False and r3["hasMore"] is False and r3["retryable"] is False

    # Stale publishGeneration alone (with servingPoolRebuildNeeded=False) also triggers pool repair.
    bump_publish_state(repo, db, serving_pool_needed=False)
    r4 = repo.migrate_legacy_catalog_shards()
    assert r4["migratedShards"] == 0 and r4["servingPoolUpdated"] is True and r4["servingPoolRebuildFailed"] is False


# ---------------------------------------------------------------------------
# Pass 14 Review Fixes (PR #16) Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("supports_tx", [True, False], ids=["tx", "non-tx"])
def test_pass14_rollback_checks_source_key_live_redirects_and_chains(monkeypatch, supports_tx):
    """Pass 14 Finding 1: Rollback checks source key sk live redirect chains (tx & non-tx) including multi-hop, cycle, max_hops, and deleted redirects."""
    src_sid, dest_sid = "shard_01", "shard_05"
    db, repo = seed_catalog_case(f"pass14_sk_redir_{int(supports_tx)}")
    (
        dc_direct_redir, dc_multihop_redir, dc_deleted_redir,
        dc_cycle_redir, dc_valid_multihop, dc_over_hops,
    ) = [pick_catalog_id_for_shard(dest_sid, 9991000 + i * 100) for i in range(6)]
    dc_self_redir, dc_self_clean = pick_catalog_id_for_shard(src_sid, 9991600), pick_catalog_id_for_shard(src_sid, 9991700)

    specs = [
        ("moviebox:p14_sk_direct", dest_sid, dc_direct_redir, "Direct Redir"),
        ("moviebox:p14_sk_multi", dest_sid, dc_multihop_redir, "Multi Redir"),
        ("moviebox:p14_sk_deleted", dest_sid, dc_deleted_redir, "Deleted Redir"),
        ("moviebox:p14_sk_cycle", dest_sid, dc_cycle_redir, "Cycle Redir"),
        ("moviebox:p14_sk_valid_multi", dest_sid, dc_valid_multihop, "Valid Multi"),
        ("moviebox:p14_h0", dest_sid, dc_over_hops, "Over Hops"),
        (dc_self_redir, src_sid, dc_self_redir, "Self Redir"),
        (dc_self_clean, src_sid, dc_self_clean, "Self Clean"),
    ]
    inline_records: Dict[str, Any] = {}
    targets_by_src: Dict[str, List[tuple[str, str]]] = {}
    for sk, ds, dc, title in specs:
        payload = legacy_meta_payload(repo, src_sid, sk, dc, media_key=f"moviebox:p14_{dc}", title=title)
        repo._catalog_record_doc(db, ds, dc).set(payload)
        inline_records[sk] = {k: v for k, v in payload.items() if k != "_legacyMigrationMeta"}
        targets_by_src[sk] = [(ds, dc)]
    repo._catalog_col(db).document(src_sid).set(catalog_shard_seed(src_sid, records=inline_records))

    # Redirects are ONLY on source keys (none on dc/canonicalId/mediaKey).
    redirects = {
        "moviebox:p14_sk_direct": "imdb:tt9999001",
        "moviebox:p14_sk_multi": "moviebox:p14_hop_x",
        "moviebox:p14_hop_x": "imdb:tt9999002",
        "moviebox:p14_sk_cycle": "moviebox:p14_cyc_y",
        "moviebox:p14_cyc_y": "moviebox:p14_sk_cycle",
        "moviebox:p14_sk_valid_multi": "moviebox:p14_vhop_1",
        "moviebox:p14_vhop_1": dc_valid_multihop,
        **{f"moviebox:p14_h{i}": f"moviebox:p14_h{i + 1}" for i in range(16)},
        "moviebox:p14_h16": dc_over_hops,
        dc_self_redir: "imdb:tt9999003",
    }
    for src, dst in redirects.items():
        repo._catalog_redirect_doc(db, src).set({"fromCanonicalId": src, "redirectTo": dst})

    _pg, psgs = repo._read_catalog_publish_state(db)
    all_keys = list(targets_by_src.keys())
    del_n, del_tgts = repo._rollback_orphaned_migration_docs(
        db, None, supports_tx, src_sid, targets_by_src, all_keys, psgs.get(src_sid, 0),
        changed_src_keys=all_keys, rollback_redirected=True,
    )
    assert del_n == 6
    assert del_tgts == {
        (dest_sid, dc_direct_redir), (dest_sid, dc_multihop_redir), (dest_sid, dc_deleted_redir),
        (dest_sid, dc_cycle_redir), (dest_sid, dc_over_hops), (src_sid, dc_self_redir),
    }
    assert repo._catalog_record_doc(db, dest_sid, dc_valid_multihop).get().exists is True
    assert repo._catalog_record_doc(db, src_sid, dc_self_clean).get().exists is True


def test_pass14_rollback_removes_obsolete_target_after_create_retries_exhausted(monkeypatch):
    # Full migration final create exhaustion with alias A -> B redirected to C deletes obsolete B.
    alias_a = "moviebox:p14_ex_alias"
    src_e = _shard_id_for_media_key(alias_a)
    target_b, dest_e = pick_other_shard_cid(src_e, 9992001)
    extras_e = pick_cids(src_e, 9993100, 51)
    recs_e = {c: record_json(c, media_key=f"moviebox:p14_e_{i}", title=f"Extra {i}") for i, c in enumerate(extras_e)}
    recs_e[alias_a] = record_json(target_b, media_key="moviebox:p14_ex_mk", title="Alias B")
    db_e, repo_e = seed_catalog_case(
        "pass14_sk_exhaust",
        redirects={alias_a: target_b},
        shards={src_e: catalog_shard_seed(src_e, records=recs_e)},
    )
    g_state = {"g": 0}

    def _abort_e(db_, _fb, _fn, n):
        if n % 2 == 0:
            if n == 10:
                repo_e._catalog_redirect_doc(db_, alias_a).set(catalog_redirect(alias_a, "imdb:tt9992999"))
            g_state["g"] += 1
            repo_e._catalog_redirect_meta_doc(db_).set({"redirectGeneration": g_state["g"]})

    intercept_tx(monkeypatch, repo_e, "_tx_create_if_absent", _abort_e)
    res_e = repo_e.migrate_legacy_catalog_shards()
    assert src_e in res_e["unresolvedShards"]
    assert repo_e._catalog_record_doc(db_e, dest_e, target_b).get().exists is False


def test_pass14_retry_reconciles_tracked_targets_against_live_redirects_before_finalize(monkeypatch):
    """Pass 14 Finding 2: Attempt 1 reconciles tracked target B against live redirects BEFORE finalizing."""
    alias_a = "moviebox:p14_retry_alias"
    src_sid = _shard_id_for_media_key(alias_a)
    target_b, dest_sid = pick_other_shard_cid(src_sid, 9994000)
    keep_cid = pick_catalog_id_for_shard(src_sid, 9994000)
    db, repo = seed_catalog_case(
        "pass14_retry_redir",
        redirects={alias_a: target_b},
        shards={
            src_sid: catalog_shard_seed(
                src_sid,
                records={
                    alias_a: record_json(target_b, media_key="moviebox:p14_retry_mk_b", title="Obsolete B"),
                    keep_cid: record_json(keep_cid, media_key="moviebox:p14_retry_mk_k", title="Keep Rec"),
                },
            )
        },
    )

    def _redirect_before_first_manifest(db_, _fb, _fn, _n):
        assert repo._catalog_record_doc(db_, dest_sid, target_b).get().exists is True
        repo._catalog_redirect_doc(db_, alias_a).set(catalog_redirect(alias_a, "imdb:tt9994999"))
        repo._catalog_redirect_meta_doc(db_).set({"redirectGeneration": 1})

    intercept_tx_once(monkeypatch, repo, "_tx_update_manifest", _redirect_before_first_manifest)
    res = repo.migrate_legacy_catalog_shards()
    assert res["migratedShards"] == 1 and res["unresolvedShards"] == []
    assert repo._catalog_record_doc(db, dest_sid, target_b).get().exists is False
    assert repo._catalog_record_doc(db, src_sid, keep_cid).get().exists is True

    src_manifest = repo._catalog_col(db).document(src_sid).get().to_dict()
    dest_manifest = repo._catalog_col(db).document(dest_sid).get().to_dict()
    assert src_manifest["migratedToPerRecordDocs"] is True
    assert keep_cid in src_manifest["canonicalIds"] and target_b not in src_manifest["canonicalIds"]
    assert target_b not in dest_manifest["canonicalIds"]
    loaded, _ = repo._load_durable_catalog_shards_from_db(db)
    assert keep_cid in loaded[src_sid].records and target_b not in loaded[dest_sid].records


def test_pass14_pending_dest_manifest_shards_persisted_and_repaired_on_rerun(monkeypatch):
    """Pass 14 Finding 3: Failed dest-only manifest rebuild persists in pendingDestManifestShards and repairs on rerun."""
    alias = "moviebox:p14_pdest_alias"
    src_sid = _shard_id_for_media_key(alias)
    target, dest_sid = pick_other_shard_cid(src_sid, 9995000)
    db, repo = seed_catalog_case(
        "pass14_pending_dest",
        redirects={alias: target},
        shards={src_sid: catalog_shard_seed(src_sid, records={alias: record_json(target, media_key="moviebox:p14_pdest_mk", title="Rescued Pending Dest")})},
        serving_pool={"records": [], "publishGeneration": 0},
    )
    fail_dest = {"active": True}

    def _conflict_dest(db_, _fb, _fn, _n):
        if fail_dest["active"]:
            bump_publish_state(repo, db_, shard_id=dest_sid, keep_flags=True)

    intercept_tx(monkeypatch, repo, "_tx_update_dest_manifest", _conflict_dest)

    r1 = repo.migrate_legacy_catalog_shards()
    assert r1["migratedShards"] == 1 and dest_sid in r1["unresolvedShards"]
    assert r1["hasMore"] is True and r1["retryable"] is True
    pm1 = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert dest_sid in (pm1.get("pendingDestManifestShards") or []) and pm1.get("servingPoolRebuildNeeded") is True

    # Concurrent _bump_catalog_publish_generation preserves both pending flags.
    repo._bump_catalog_publish_generation(db, None, {src_sid})
    pm_after_bump = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert dest_sid in (pm_after_bump.get("pendingDestManifestShards") or []) and pm_after_bump.get("servingPoolRebuildNeeded") is True

    fail_dest["active"] = False
    r2 = repo.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert r2["migratedShards"] == 0 and r2["unresolvedShards"] == []
    assert r2["servingPoolUpdated"] is True and r2["hasMore"] is False and r2["retryable"] is False
    pm2 = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert (pm2.get("pendingDestManifestShards") or []) == [] and pm2.get("servingPoolRebuildNeeded") is False
    assert target in repo._catalog_col(db).document(dest_sid).get().to_dict()["canonicalIds"]
    assert target in {r["canonicalId"] for r in repo._catalog_col(db).document("serving_pool").get().to_dict()["records"]}


# ---------------------------------------------------------------------------
# Pass 15 Review Fixes (PR #16) Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("supports_tx", [True, False], ids=["tx", "non-tx"])
def test_pass15_global_publish_gen_mismatch_retries_dest_and_source_manifests(monkeypatch, supports_tx):
    """Pass 15 Finding 1: Both dest-only and source manifest rebuilds (tx & non-tx) retry on global generation bump, and _tx_ensure_pending_dest bumps generation."""
    def _hook_global_mismatch(repo_obj, db_obj, tx_name, mutate_fn):
        inj = {"done": False, "saw_mismatch": False}
        if supports_tx:
            orig_tx = repo_obj._run_db_tx

            def _wrapped_tx(db_, *args, **kwargs):
                fn = args[1] if len(args) >= 2 else None
                if not inj["done"] and getattr(fn, "__name__", "") == tx_name:
                    inj["done"] = True
                    mutate_fn()
                out = orig_tx(db_, *args, **kwargs)
                if getattr(fn, "__name__", "") == tx_name and out[0] == "publish_gen_mismatch":
                    inj["saw_mismatch"] = True
                return out

            monkeypatch.setattr(repo_obj, "_run_db_tx", _wrapped_tx)
        else:
            monkeypatch.setattr(repo_obj, "_require_db", lambda _db=db_obj: NonTransactionalFirestore(_db))
            orig_read = repo_obj._read_catalog_publish_state
            calls = {"n": 0}

            def _wrapped_read(db_):
                out = orig_read(db_)
                calls["n"] += 1
                if not inj["done"] and calls["n"] == 1:
                    inj["done"] = True
                    mutate_fn()
                elif calls["n"] >= 2:
                    inj["saw_mismatch"] = True
                return out

            monkeypatch.setattr(repo_obj, "_read_catalog_publish_state", _wrapped_read)
        return inj

    # (A) Destination-only manifest rebuild (tx & non-tx)
    tsid, other_src = "shard_05", "shard_01"
    rec_existing, rec_concurrent = pick_catalog_id_for_shard(tsid, 9981000), pick_catalog_id_for_shard(tsid, 9981100)
    db, repo = seed_catalog_case(
        f"pass15_dest_ggen_{int(supports_tx)}",
        record_docs=[(tsid, rec_existing, record_json(rec_existing, media_key="moviebox:p15_dg_1", title="Existing"))],
        shards={tsid: catalog_shard_seed(tsid, migrated=True, publish_generation=1, record_count=0, canonical_ids=[], records={})},
        publish_state={"generation": 10, "shardGenerations": {tsid: 1}, "servingPoolRebuildNeeded": True, "pendingDestManifestShards": [tsid]},
    )

    def _mutate_dest():
        repo._catalog_record_doc(db, tsid, rec_concurrent).set(record_json(rec_concurrent, media_key="moviebox:p15_dg_2", title="Concurrent Cross-Shard"))
        repo._global_meta_doc(db, "catalog_publish_state").set({
            "generation": 11, "shardGenerations": {tsid: 1, other_src: 1},
            "servingPoolRebuildNeeded": True, "pendingDestManifestShards": [tsid],
        })

    inj = _hook_global_mismatch(repo, db, "_tx_update_dest_manifest", _mutate_dest)
    res = repo.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert inj["done"] is True and inj["saw_mismatch"] is True
    assert res["unresolvedShards"] == [] and res["hasMore"] is False
    dest_manifest = repo._catalog_col(db).document(tsid).get().to_dict()
    assert {rec_existing, rec_concurrent}.issubset(dest_manifest["canonicalIds"])
    pm_after = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert (pm_after.get("pendingDestManifestShards") or []) == [] and int(pm_after["generation"]) >= 12

    # (B) Source manifest rebuild (tx & non-tx)
    src_sid, other_sid = "shard_02", "shard_06"
    src_cid = pick_catalog_id_for_shard(src_sid, 9982000)
    db_s, repo_s = seed_catalog_case(
        f"pass15_src_ggen_{int(supports_tx)}",
        shards={
            src_sid: catalog_shard_seed(
                src_sid, publish_generation=2,
                records={src_cid: record_json(src_cid, media_key="moviebox:p15_sg_1", title="Src Record")},
            )
        },
        publish_state={"generation": 20, "shardGenerations": {src_sid: 2}, "servingPoolRebuildNeeded": False, "pendingDestManifestShards": []},
    )

    def _mutate_src():
        repo_s._global_meta_doc(db_s, "catalog_publish_state").set({
            "generation": 21, "shardGenerations": {src_sid: 2, other_sid: 1},
            "servingPoolRebuildNeeded": True, "pendingDestManifestShards": [other_sid],
        })

    inj_s = _hook_global_mismatch(repo_s, db_s, "_tx_update_manifest", _mutate_src)
    res_s = repo_s.migrate_legacy_catalog_shards(max_shards=1)
    assert inj_s["done"] is True and inj_s["saw_mismatch"] is True
    assert res_s["migratedShards"] == 1 and src_sid not in res_s["unresolvedShards"]
    assert int(repo_s._global_meta_doc(db_s, "catalog_publish_state").get().to_dict()["generation"]) >= 22

    # (C) _tx_ensure_pending_dest (tx & non-tx) bumps global generation when adding tsid.
    tsid_p = "shard_04"
    rec_p = pick_catalog_id_for_shard(tsid_p, 9983000)
    alias_p = "moviebox:p15_ep_alias"
    src_p = _shard_id_for_media_key(alias_p)
    if src_p == tsid_p:
        alias_p = "moviebox:p15_ep_alias_alt"
        src_p = _shard_id_for_media_key(alias_p)
    assert src_p != tsid_p
    db_p, repo_p = seed_catalog_case(
        f"pass15_ensure_pdest_{int(supports_tx)}",
        redirects={alias_p: rec_p},
        shards={src_p: catalog_shard_seed(src_p, records={alias_p: record_json(rec_p, media_key="moviebox:p15_ep_mk", title="Ensure Pending")})},
    )
    gen_before_ensure = {"val": None}

    if supports_tx:
        intercept_tx(
            monkeypatch,
            repo_p,
            "_tx_update_dest_manifest",
            lambda db_, _fb, _fn, _n: gen_before_ensure.__setitem__(
                "val", bump_publish_state(repo_p, db_p, serving_pool_needed=True, clear_pending=True)
            ),
        )
    else:
        monkeypatch.setattr(repo_p, "_require_db", lambda _db=db_p: NonTransactionalFirestore(_db))
        orig_read_ps_p = repo_p._read_catalog_publish_state
        ps_calls_p = {"n": 0}

        def _force_dest_fail_ntx(db_):
            out = orig_read_ps_p(db_)
            ps_calls_p["n"] += 1
            if ps_calls_p["n"] in (2, 3, 4):
                gen_before_ensure["val"] = bump_publish_state(repo_p, db_p, serving_pool_needed=True, clear_pending=True)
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
    alias_a = "moviebox:p15_journal_alias"
    src_sid = _shard_id_for_media_key(alias_a)
    target_b, dest_sid = pick_other_shard_cid(src_sid, 9984000)
    keep_cid = pick_catalog_id_for_shard(src_sid, 9984000)
    target_c = "imdb:tt9984999"
    rec_b_json = record_json(target_b, media_key="moviebox:p15_j_mk_b", title="Obsolete B")
    rec_keep_json = record_json(keep_cid, media_key="moviebox:p15_j_mk_k", title="Keep Local")

    # (A) Transactional path: crash right after _tx_create_if_absent commits target B + journal.
    db, repo1 = seed_catalog_case(
        "pass15_journal_tx",
        redirects={alias_a: target_b},
        shards={
            src_sid: catalog_shard_seed(src_sid, records={alias_a: rec_b_json, keep_cid: rec_keep_json}),
            dest_sid: catalog_shard_seed(dest_sid, migrated=True, record_count=1, canonical_ids=[target_b], records={}),
        },
    )
    intercept_tx(
        monkeypatch, repo1, "_tx_update_manifest",
        lambda *_a: (_ for _ in ()).throw(RuntimeError("simulated crash before finalize")),
    )
    with pytest.raises(RuntimeError, match="simulated crash before finalize"):
        repo1.migrate_legacy_catalog_shards()

    assert repo1._catalog_record_doc(db, dest_sid, target_b).get().exists is True
    j_snap = repo1._global_meta_doc(db, f"catalog_migration_journal_{src_sid}").get()
    assert j_snap.exists is True and [dest_sid, target_b] in j_snap.to_dict()["targetsBySrcKey"][alias_a]

    repo1._catalog_redirect_doc(db, alias_a).set(catalog_redirect(alias_a, target_c))
    repo2 = make_ei_v3_repository("pass15_journal_tx", db=db)
    res2 = repo2.migrate_legacy_catalog_shards()
    assert res2["migratedShards"] == 1 and res2["unresolvedShards"] == []
    assert repo2._catalog_record_doc(db, dest_sid, target_b).get().exists is False
    assert target_b not in repo2._catalog_col(db).document(dest_sid).get().to_dict()["canonicalIds"]
    assert repo2._catalog_record_doc(db, src_sid, keep_cid).get().exists is True
    assert repo2._global_meta_doc(db, f"catalog_migration_journal_{src_sid}").get().exists is False

    # (B) Non-tx path: write-ahead journal written strictly BEFORE _batch_set, and deleted on finalize.
    db_n, repo_n1 = seed_catalog_case(
        "pass15_journal_ntx",
        redirects={alias_a: target_b},
        shards={src_sid: catalog_shard_seed(src_sid, records={alias_a: rec_b_json, keep_cid: rec_keep_json})},
    )
    monkeypatch.setattr(repo_n1, "_require_db", lambda _db=db_n: NonTransactionalFirestore(_db))
    orig_bset = repo_n1._batch_set
    journal_existed_before_bset = {"ok": False}

    def _fail_after_writing_b(db_, writes):
        journal_existed_before_bset["ok"] = bool(repo_n1._global_meta_doc(db_n, f"catalog_migration_journal_{src_sid}").get().exists)
        if writes:
            orig_bset(db_, writes[:1])
        raise RuntimeError("simulated mid-batch crash")

    monkeypatch.setattr(repo_n1, "_batch_set", _fail_after_writing_b)
    with pytest.raises(RuntimeError, match="simulated mid-batch crash"):
        repo_n1.migrate_legacy_catalog_shards()
    assert journal_existed_before_bset["ok"] is True
    assert repo_n1._global_meta_doc(db_n, f"catalog_migration_journal_{src_sid}").get().exists is True

    repo_n1._catalog_redirect_doc(db_n, alias_a).set(catalog_redirect(alias_a, target_c))
    repo_n2 = make_ei_v3_repository("pass15_journal_ntx", db=db_n)
    monkeypatch.setattr(repo_n2, "_require_db", lambda _db=db_n: NonTransactionalFirestore(_db))
    res_n2 = repo_n2.migrate_legacy_catalog_shards()
    assert res_n2["migratedShards"] == 1
    assert repo_n2._catalog_record_doc(db_n, dest_sid, target_b).get().exists is False
    assert repo_n2._catalog_record_doc(db_n, src_sid, keep_cid).get().exists is True
    assert repo_n2._global_meta_doc(db_n, f"catalog_migration_journal_{src_sid}").get().exists is False


def test_pass15_nontx_dest_and_serving_pool_crash_safe_ordering(monkeypatch):
    """Pass 15 Finding 3: Non-tx dest & serving_pool repairs write data FIRST and only clear pending flags after success."""
    tsid = "shard_05"
    target = pick_catalog_id_for_shard(tsid, 9985000)
    db, repo = seed_catalog_case(
        "pass15_nontx_order",
        record_docs=[(tsid, target, record_json(target, media_key="moviebox:p15_ord_mk", title="Order Check Record"))],
        shards={tsid: catalog_shard_seed(tsid, migrated=True, publish_generation=1, record_count=0, canonical_ids=[], records={})},
        serving_pool={"records": [], "publishGeneration": 0},
        publish_state={"generation": 5, "shardGenerations": {tsid: 1}, "servingPoolRebuildNeeded": True, "pendingDestManifestShards": [tsid]},
    )

    write_log: List[str] = []
    fail_target = {"doc": tsid}

    def _on_set(doc_id, _data, _merge):
        if fail_target["doc"] == doc_id:
            raise RuntimeError(f"boom on {doc_id}")
        write_log.append(doc_id)

    monkeypatch.setattr(
        repo, "_require_db",
        lambda: _NoTxDocInterceptDb(db, on_set=_on_set, on_delete=lambda doc_id: write_log.append(f"del:{doc_id}")),
    )

    # 1. dest_ref.set raises -> tsid MUST remain in pendingDestManifestShards!
    with pytest.raises(RuntimeError, match=f"boom on {tsid}"):
        repo.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    pm_after_dest_fail = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert tsid in (pm_after_dest_fail.get("pendingDestManifestShards") or [])
    assert pm_after_dest_fail.get("servingPoolRebuildNeeded") is True and write_log == []

    # 2. dest_ref.set succeeds, pool_ref.set raises -> dest written BEFORE catalog_publish_state.
    fail_target["doc"] = "serving_pool"
    with pytest.raises(RuntimeError, match="boom on serving_pool"):
        repo.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert write_log[:2] == [tsid, "catalog_publish_state"]
    pm_after_pool_fail = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert (pm_after_pool_fail.get("pendingDestManifestShards") or []) == [] and pm_after_pool_fail.get("servingPoolRebuildNeeded") is True
    assert target in repo._catalog_col(db).document(tsid).get().to_dict()["canonicalIds"]

    # 3. Rerun repairs serving_pool FIRST and clears servingPoolRebuildNeeded AFTER success.
    write_log.clear()
    fail_target["doc"] = None
    res_ok = repo.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert res_ok["servingPoolUpdated"] is True and res_ok["hasMore"] is False
    assert write_log == ["serving_pool", "catalog_publish_state"]
    assert repo._global_meta_doc(db, "catalog_publish_state").get().to_dict().get("servingPoolRebuildNeeded") is False
    assert target in {r["canonicalId"] for r in repo._catalog_col(db).document("serving_pool").get().to_dict()["records"]}


def test_pass16_nontx_dest_and_source_manifest_crash_recovery(monkeypatch):
    """Pass 16 Finding 1: Crash after dest_ref.set (dest.gen > meta.shardGen) self-heals while mid-stream bump retries."""
    tsid = "shard_05"
    rec_a, rec_b = pick_catalog_id_for_shard(tsid, 9991000), pick_catalog_id_for_shard(tsid, 9991500)
    db, repo1 = seed_catalog_case(
        "pass16_dest_crash",
        record_docs=[(tsid, rec_a, record_json(rec_a, media_key="moviebox:p16_d_a", title="Rec A"))],
        shards={tsid: catalog_shard_seed(tsid, migrated=True, publish_generation=1, record_count=0, canonical_ids=[], records={})},
        serving_pool={"records": [], "publishGeneration": 0},
        publish_state={"generation": 5, "shardGenerations": {tsid: 1}, "servingPoolRebuildNeeded": True, "pendingDestManifestShards": [tsid]},
    )

    def _fail_meta(doc_id, _data, _merge):
        if doc_id == "catalog_publish_state":
            raise RuntimeError("crash after dest_ref.set")

    monkeypatch.setattr(repo1, "_require_db", lambda: _NoTxDocInterceptDb(db, on_set=_fail_meta))
    with pytest.raises(RuntimeError, match="crash after dest_ref.set"):
        repo1.migrate_legacy_catalog_shards(start_after_shard="shard_07")

    assert repo1._catalog_col(db).document(tsid).get().to_dict()["publishGeneration"] == 2
    pm_crashed = repo1._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert pm_crashed["shardGenerations"][tsid] == 1 and tsid in pm_crashed["pendingDestManifestShards"]

    # Rerun on a fresh non-tx repo self-heals cleanly without looping!
    repo2 = make_ei_v3_repository("pass16_dest_crash", db=db)
    monkeypatch.setattr(repo2, "_require_db", lambda: NonTransactionalFirestore(db))
    res_heal = repo2.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert res_heal["unresolvedShards"] == [] and res_heal["hasMore"] is False
    dest_healed = repo2._catalog_col(db).document(tsid).get().to_dict()
    assert rec_a in dest_healed["canonicalIds"] and dest_healed["publishGeneration"] >= 3
    pm_healed = repo2._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert pm_healed["pendingDestManifestShards"] == [] and pm_healed["servingPoolRebuildNeeded"] is False
    assert pm_healed["shardGenerations"][tsid] == dest_healed["publishGeneration"]
    assert pm_healed["generation"] >= dest_healed["publishGeneration"]

    # (B) Mid-stream concurrent write bumping dest.publishGeneration STILL triggers retry.
    repo3 = make_ei_v3_repository("pass16_dest_crash", db=db)
    monkeypatch.setattr(repo3, "_require_db", lambda: NonTransactionalFirestore(db))
    cur_dest_gen = int(repo3._catalog_col(db).document(tsid).get().to_dict()["publishGeneration"])
    cur_pm = repo3._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    repo3._global_meta_doc(db, "catalog_publish_state").set({
        "generation": int(cur_pm["generation"]), "shardGenerations": {tsid: cur_dest_gen - 1},
        "servingPoolRebuildNeeded": True, "pendingDestManifestShards": [tsid],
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
                repo3._catalog_record_doc(db, tsid, rec_b).set(record_json(rec_b, media_key="moviebox:p16_d_b", title="Rec B"))
                d_ref = repo3._catalog_col(db).document(tsid)
                d_data = d_ref.get().to_dict()
                d_data["publishGeneration"] = cur_dest_gen + 1
                d_ref.set(d_data, merge=False)
            return res

        def __getattr__(self, name):
            return getattr(self._inner, name)

    monkeypatch.setattr(
        repo3, "_catalog_records_col",
        lambda db_, sid_: _StreamInjectCol(orig_col_stream(db_, sid_)) if sid_ == tsid else orig_col_stream(db_, sid_),
    )
    res_retry = repo3.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert inj["done"] is True and inj["attempts"] >= 2 and res_retry["unresolvedShards"] == []
    dest_after_retry = repo3._catalog_col(db).document(tsid).get().to_dict()
    assert {rec_a, rec_b}.issubset(dest_after_retry["canonicalIds"])
    assert dest_after_retry["publishGeneration"] >= cur_dest_gen + 2
    pm_after_retry = repo3._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert pm_after_retry["pendingDestManifestShards"] == [] and pm_after_retry["generation"] >= dest_after_retry["publishGeneration"]

    # (C) Source manifest with publishGeneration > meta.shardGenerations[src_sid] also self-heals.
    src_sid = "shard_02"
    src_cid = pick_catalog_id_for_shard(src_sid, 9991800)
    db_s, repo_s = seed_catalog_case(
        "pass16_src_crash",
        shards={
            src_sid: catalog_shard_seed(
                src_sid, publish_generation=7,
                records={src_cid: record_json(src_cid, media_key="moviebox:p16_s_a", title="Src A")},
            )
        },
        publish_state={"generation": 4, "shardGenerations": {src_sid: 3}, "servingPoolRebuildNeeded": False, "pendingDestManifestShards": []},
    )
    monkeypatch.setattr(repo_s, "_require_db", lambda: NonTransactionalFirestore(db_s))
    res_s = repo_s.migrate_legacy_catalog_shards(max_shards=1)
    assert res_s["migratedShards"] == 1 and res_s["unresolvedShards"] == []
    assert repo_s._catalog_col(db_s).document(src_sid).get().to_dict()["publishGeneration"] == 8
    pm_s = repo_s._global_meta_doc(db_s, "catalog_publish_state").get().to_dict()
    assert pm_s["shardGenerations"][src_sid] == 8 and pm_s["generation"] >= 8


def test_pass16_nontx_serving_pool_crash_recovery(monkeypatch):
    """Pass 16 Finding 2: Crash after pool_ref.set (pool.gen > meta.gen) self-heals and clears servingPoolRebuildNeeded."""
    cid = "imdb:tt9992001"
    sid = _shard_id_for_media_key(cid)
    db, repo = seed_catalog_case(
        "pass16_pool_crash",
        record_docs=[(sid, cid, record_json(cid, media_key="moviebox:p16_pool_1", title="Pool Rec"))],
        shards={sid: catalog_shard_seed(sid, migrated=True, publish_generation=2, record_count=1, canonical_ids=[cid], records={})},
        serving_pool={"records": [], "publishGeneration": 6},
        publish_state={"generation": 5, "shardGenerations": {sid: 2}, "servingPoolRebuildNeeded": True, "pendingDestManifestShards": []},
    )
    monkeypatch.setattr(repo, "_require_db", lambda: NonTransactionalFirestore(db))

    res = repo.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert res["servingPoolUpdated"] is True and res["servingPoolRebuildFailed"] is False and res["hasMore"] is False
    pool_after = repo._catalog_col(db).document("serving_pool").get().to_dict()
    pm_after = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert pool_after["publishGeneration"] == 7 and pm_after["generation"] == 7
    assert pm_after["servingPoolRebuildNeeded"] is False
    assert cid in {r["canonicalId"] for r in pool_after["records"]}

    # Also verify pool.publishGeneration > meta.generation triggers rebuild even when flag is False.
    repo._catalog_col(db).document("serving_pool").set({"records": [], "publishGeneration": 12})
    repo._global_meta_doc(db, "catalog_publish_state").set({
        "generation": 7, "shardGenerations": {sid: 2}, "servingPoolRebuildNeeded": False, "pendingDestManifestShards": [],
    })
    res2 = repo.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert res2["servingPoolUpdated"] is True
    pool_after2 = repo._catalog_col(db).document("serving_pool").get().to_dict()
    pm_after2 = repo._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert pool_after2["publishGeneration"] == 13 and pm_after2["generation"] == 13
    assert pm_after2["servingPoolRebuildNeeded"] is False
    assert cid in {r["canonicalId"] for r in pool_after2["records"]}


@pytest.mark.parametrize("supports_tx", [True, False], ids=["tx", "non-tx"])
def test_pass16_rollback_durably_persists_pending_dest_shards(monkeypatch, supports_tx):
    """Pass 16 Finding 3: Rollback crash after deleting cross-shard orphan retains pendingDestManifestShards (tx & non-tx)."""
    from ei.v3_repository import _get_fb_firestore

    alias_a = "moviebox:p16_rb_alias"
    src_sid = _shard_id_for_media_key(alias_a)
    target_b, dest_sid = pick_other_shard_cid(src_sid, 9993000)
    db, repo1 = seed_catalog_case(
        f"pass16_rb_pdest_{int(supports_tx)}",
        shards={
            src_sid: catalog_shard_seed(src_sid, migrated=True, publish_generation=1, record_count=0, canonical_ids=[], records={}),
            dest_sid: catalog_shard_seed(dest_sid, migrated=True, publish_generation=1, record_count=1, canonical_ids=[target_b], records={}),
        },
        serving_pool={"records": [record_json(target_b, media_key="moviebox:p16_rb_mk", title="Orphan B")], "publishGeneration": 1},
        publish_state={"generation": 3, "shardGenerations": {src_sid: 1, dest_sid: 1}, "servingPoolRebuildNeeded": False, "pendingDestManifestShards": []},
    )
    repo1._catalog_record_doc(db, dest_sid, target_b).set(
        legacy_meta_payload(repo1, src_sid, alias_a, target_b, media_key="moviebox:p16_rb_mk", title="Orphan B")
    )

    if not supports_tx:
        monkeypatch.setattr(repo1, "_require_db", lambda _db=db: NonTransactionalFirestore(_db))
        orig_bdel = repo1._batch_delete
        write_ahead_verified = {"ok": False}

        def _crash_after_delete(db_, refs):
            pm_now = repo1._global_meta_doc(db, "catalog_publish_state").get().to_dict()
            write_ahead_verified["ok"] = (
                dest_sid in (pm_now.get("pendingDestManifestShards") or [])
                and pm_now.get("servingPoolRebuildNeeded") is True
            )
            orig_bdel(db_, refs)
            raise RuntimeError("crash after non-tx delete")

        monkeypatch.setattr(repo1, "_batch_delete", _crash_after_delete)
        with pytest.raises(RuntimeError, match="crash after non-tx delete"):
            repo1._rollback_orphaned_migration_docs(db, None, False, src_sid, {alias_a: [(dest_sid, target_b)]}, [alias_a], 1)
        assert write_ahead_verified["ok"] is True
    else:
        del_n, del_tgts, aborted = repo1._rollback_orphaned_migration_docs_with_status(
            db, _get_fb_firestore(), True, src_sid, {alias_a: [(dest_sid, target_b)]}, [alias_a], 1
        )
        assert del_n == 1 and del_tgts == {(dest_sid, target_b)} and aborted is False

    assert repo1._catalog_record_doc(db, dest_sid, target_b).get().exists is False
    pm_mid = repo1._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert dest_sid in pm_mid["pendingDestManifestShards"] and pm_mid["servingPoolRebuildNeeded"] is True
    assert pm_mid["shardGenerations"][src_sid] == 1

    repo2 = make_ei_v3_repository(f"pass16_rb_pdest_{int(supports_tx)}", db=db)
    if not supports_tx:
        monkeypatch.setattr(repo2, "_require_db", lambda _db=db: NonTransactionalFirestore(_db))
    res = repo2.migrate_legacy_catalog_shards(start_after_shard="shard_07")
    assert res["unresolvedShards"] == [] and res["hasMore"] is False
    assert target_b not in repo2._catalog_col(db).document(dest_sid).get().to_dict()["canonicalIds"]
    assert target_b not in {r["canonicalId"] for r in repo2._catalog_col(db).document("serving_pool").get().to_dict()["records"]}
    pm_done = repo2._global_meta_doc(db, "catalog_publish_state").get().to_dict()
    assert pm_done["pendingDestManifestShards"] == [] and pm_done["servingPoolRebuildNeeded"] is False


@pytest.mark.parametrize(
    "case", ["deleted_manifest", "empty_migrated_manifest"]
)
def test_pass16_orphan_journal_recovery_when_manifest_deleted_or_migrated(case):
    """Pass 16 Finding 4: Orphan journals recover even when source manifest is deleted or empty+migratedToPerRecordDocs=True."""
    deleted = case == "deleted_manifest"
    src_sid, dest_sid = ("shard_00", "shard_03") if deleted else ("shard_01", "shard_04")
    base_n = 9994000 if deleted else 9995000
    orphan_same = pick_catalog_id_for_shard(src_sid, base_n)
    orphan_cross = pick_catalog_id_for_shard(dest_sid, base_n + 200)
    auth_sid = dest_sid if deleted else src_sid
    auth_cid = pick_catalog_id_for_shard(auth_sid, base_n + 400)

    db, repo = seed_catalog_case(
        f"pass16_j_{case}",
        shards={
            **({} if deleted else {src_sid: catalog_shard_seed(src_sid, migrated=True, publish_generation=1, record_count=2, canonical_ids=[orphan_same, auth_cid], records={})}),
            dest_sid: catalog_shard_seed(
                dest_sid, migrated=True, publish_generation=1,
                canonical_ids=[orphan_cross, auth_cid] if deleted else [orphan_cross],
                record_count=2 if deleted else 1,
                records={},
            ),
        },
        journals={
            src_sid: {
                "targetsBySrcKey": {
                    orphan_same: [[src_sid, orphan_same]],
                    orphan_cross: [[dest_sid, orphan_cross]],
                    auth_cid: [[auth_sid, auth_cid]],
                },
                "updatedAtMs": 1,
            }
        },
    )
    repo._catalog_record_doc(db, src_sid, orphan_same).set(
        legacy_meta_payload(repo, src_sid, orphan_same, orphan_same, media_key=f"moviebox:p16_{case}_1", title="Orphan Same")
    )
    repo._catalog_record_doc(db, dest_sid, orphan_cross).set(
        legacy_meta_payload(repo, src_sid, orphan_cross, orphan_cross, media_key=f"moviebox:p16_{case}_2", title="Orphan Cross")
    )
    repo._catalog_record_doc(db, auth_sid, auth_cid).set(
        record_json(auth_cid, media_key=f"moviebox:p16_{case}_3", title="Authoritative")
    )

    res = repo.migrate_legacy_catalog_shards(max_shards=0, start_after_shard="shard_07")
    assert res["unresolvedShards"] == [] and res["hasMore"] is False and res["retryable"] is False
    assert repo._catalog_record_doc(db, src_sid, orphan_same).get().exists is False
    assert repo._catalog_record_doc(db, dest_sid, orphan_cross).get().exists is False
    assert repo._catalog_record_doc(db, auth_sid, auth_cid).get().exists is True
    if deleted:
        assert repo._catalog_col(db).document(src_sid).get().exists is False
        dest_after = repo._catalog_col(db).document(dest_sid).get().to_dict()
        assert orphan_cross not in dest_after["canonicalIds"] and auth_cid in dest_after["canonicalIds"]
    else:
        src_after = repo._catalog_col(db).document(src_sid).get().to_dict()
        assert orphan_same not in src_after["canonicalIds"] and auth_cid in src_after["canonicalIds"]
        assert orphan_cross not in repo._catalog_col(db).document(dest_sid).get().to_dict()["canonicalIds"]
    assert repo._global_meta_doc(db, f"catalog_migration_journal_{src_sid}").get().exists is False


@pytest.mark.parametrize(
    "mode", ["crash_before_journal_delete", "caught_journal_delete_error"]
)
def test_pass17_nontx_finalized_manifest_crash_or_journal_delete_failure_preserves_migrated_records(monkeypatch, mode):
    """Pass 17 Critical: Orphan recovery never deletes records committed by a finalized non-tx manifest."""
    src_sid, dest_sid = "shard_02", "shard_05"
    same_cid = pick_catalog_id_for_shard(src_sid, 9996000)
    cross_mk = next(f"moviebox:p17_mk_{n}" for n in range(9996200, 9996900) if _shard_id_for_media_key(f"moviebox:p17_mk_{n}") == src_sid)
    cross_cid = pick_catalog_id_for_shard(dest_sid, 9996500)
    db, repo1 = seed_catalog_case(
        f"pass17_j_{mode}",
        shards={
            src_sid: catalog_shard_seed(
                src_sid,
                records={
                    same_cid: record_json(same_cid, media_key="moviebox:p17_same", title="Same Migrated"),
                    cross_mk: record_json(cross_cid, media_key=cross_mk, title="Cross Migrated"),
                },
            )
        },
    )

    no_tx = NonTransactionalFirestore(db)
    monkeypatch.setattr(repo1, "_require_db", lambda _ntx=no_tx: _ntx)
    journal_doc_id = f"catalog_migration_journal_{src_sid}"
    orig_global_meta = repo1._global_meta_doc
    err_cls = BaseException if mode == "crash_before_journal_delete" else RuntimeError
    err_msg = "hard crash before journal delete" if mode == "crash_before_journal_delete" else "simulated journal delete failure"

    class _FailDeleteRef:
        def __init__(self, inner):
            self._inner = inner

        def delete(self):
            raise err_cls(err_msg)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    monkeypatch.setattr(
        repo1, "_global_meta_doc",
        lambda db_, doc_name: _FailDeleteRef(orig_global_meta(db_, doc_name)) if doc_name == journal_doc_id else orig_global_meta(db_, doc_name),
    )
    if mode == "crash_before_journal_delete":
        with pytest.raises(BaseException, match=err_msg):
            repo1.migrate_legacy_catalog_shards(max_shards=1)
    else:
        assert repo1.migrate_legacy_catalog_shards(max_shards=1)["unresolvedShards"] == []

    m_mid = repo1._catalog_col(db).document(src_sid).get().to_dict()
    assert m_mid["migratedToPerRecordDocs"] is True and m_mid["records"] == {}
    assert orig_global_meta(db, journal_doc_id).get().exists is True

    repo2 = make_ei_v3_repository(f"pass17_j_{mode}", db=db)
    monkeypatch.setattr(repo2, "_require_db", lambda _ntx=no_tx: _ntx)
    res2 = repo2.migrate_legacy_catalog_shards(max_shards=0, start_after_shard="shard_07")
    assert res2["unresolvedShards"] == [] and res2["hasMore"] is False and res2["retryable"] is False
    assert repo2._catalog_record_doc(db, src_sid, same_cid).get().exists is True
    assert repo2._catalog_record_doc(db, src_sid, cross_mk).get().exists is True
    assert repo2._global_meta_doc(db, journal_doc_id).get().exists is False
