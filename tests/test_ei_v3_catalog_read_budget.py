"""Synthetic Firestore read-budget tests for the EI v3 catalogue (stub counts, NOT production metrics).

Proves which repository paths avoid the full 8-shard + per-title subcollection load:
- serving-pool retrieval: 1 document read
- canonical-ID resolution: manifest-only (8 shard docs, zero per-title reads) and cached afterwards
- single / batch record resolve: manifests + bounded point reads
and documents the baseline cost of the full load (used only by ingestion/backfill/upsert).
"""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from ei import v3_catalog
from ei.v3_models import CatalogRecordV3
from ei.v3_repository import CATALOG_SHARD_COUNT, EiV3Repository
from tests import test_ei_v3_storage_concurrency_security as _stub

N_TITLES = 40
PREFIX = "budget"


class _Counter:
    def __init__(self) -> None:
        self.doc_reads: List[str] = []
        self.stream_docs: List[str] = []

    def reset(self) -> None:
        self.doc_reads.clear()
        self.stream_docs.clear()

    @property
    def shard_doc_reads(self) -> int:
        return sum(1 for p in self.doc_reads if p.count("/") == 1 and "/shard_" in p)

    @property
    def serving_pool_reads(self) -> int:
        return sum(1 for p in self.doc_reads if p.endswith("/serving_pool"))

    @property
    def per_title_reads(self) -> int:
        return sum(1 for p in self.doc_reads if "/records/" in p) + len(self.stream_docs)

    @property
    def total_doc_reads(self) -> int:
        return len(self.doc_reads) + len(self.stream_docs)


@pytest.fixture()
def counted_db(monkeypatch: pytest.MonkeyPatch):
    counter = _Counter()
    orig_get = _stub._MemDocRef.get
    orig_stream = _stub._MemQuery.stream
    orig_get_all = _stub.InMemoryFirestoreDb.get_all

    def _get(self, transaction: Any = None):  # noqa: ANN001
        snap = orig_get(self, transaction)
        counter.doc_reads.append("/".join(self._path))
        return snap

    def _get_all(self, refs):  # noqa: ANN001
        ref_list = list(refs)
        counter.doc_reads.extend("/".join(r._path) for r in ref_list)
        return orig_get_all(self, ref_list)

    def _stream(self):  # noqa: ANN001
        out = orig_stream(self)
        counter.stream_docs.extend(f"{'/'.join(self._path)}/{s.id}" for s in out)
        return out

    monkeypatch.setattr(_stub._MemDocRef, "get", _get)
    monkeypatch.setattr(_stub.InMemoryFirestoreDb, "get_all", _get_all)
    monkeypatch.setattr(_stub._MemQuery, "stream", _stream)

    db = _stub._MemFirestore()
    seed = EiV3Repository(prefix=PREFIX, db_override=db)
    records: List[CatalogRecordV3] = []
    for i in range(N_TITLES):
        rec = v3_catalog.normalize_subject_to_catalog_record(
            {
                "subject_id": f"bud_{i}",
                "title": f"Budget Title {i}",
                "subject_type": 1 if i % 2 == 0 else 2,
                "imdb_id": f"tt{9000000 + i}",
                "genres": ["Drama"],
            }
        )
        assert rec is not None
        records.append(rec)
    assert seed.upsert_catalog_records(records) == N_TITLES
    counter.reset()
    return db, counter, records


def _cold(db: Any) -> EiV3Repository:
    return EiV3Repository(prefix=PREFIX, db_override=db)


def test_serving_pool_is_one_document_read(counted_db):
    db, counter, _ = counted_db
    repo = _cold(db)
    pool = repo.get_catalog_serving_pool()
    assert len(pool) == N_TITLES
    assert counter.total_doc_reads == 1
    assert counter.serving_pool_reads == 1
    assert counter.per_title_reads == 0
    assert repo._fs_full_scans == 0

    # Warm instance: zero additional reads, counted as cache hit
    hits_before = repo._cache_hits
    repo.get_catalog_serving_pool()
    assert counter.total_doc_reads == 1
    assert repo._cache_hits == hits_before + 1


def test_resolve_canonical_id_uses_manifests_only_and_caches(counted_db):
    db, counter, records = counted_db
    repo = _cold(db)
    key = "imdb:tt9000007"
    assert repo.resolve_canonical_id(key) == records[7].canonicalId
    assert counter.shard_doc_reads == CATALOG_SHARD_COUNT
    assert counter.per_title_reads == 0
    assert repo._fs_full_scans == 0

    after_first = counter.total_doc_reads
    # Different key resolved from the same cached manifest index: no extra reads.
    assert repo.resolve_canonical_id("imdb:tt9000011") == records[11].canonicalId
    assert counter.total_doc_reads == after_first
    assert repo._fs_full_scans == 0


def test_resolve_record_and_batch_use_bounded_point_reads(counted_db):
    db, counter, records = counted_db
    repo = _cold(db)
    rec = repo.resolve_catalog_record("imdb:tt9000003")
    assert rec is not None and rec.canonicalId == records[3].canonicalId
    assert counter.shard_doc_reads == CATALOG_SHARD_COUNT
    assert counter.per_title_reads == 1
    assert repo._fs_full_scans == 0

    counter.reset()
    keys = [f"imdb:tt{9000000 + i}" for i in (1, 2, 5, 9, 13)]
    out = repo.resolve_catalog_records_batch(keys)
    assert len(out) == len(keys)
    # Manifests already cached: only the 5 per-title point reads (one batch) are paid.
    assert counter.shard_doc_reads == 0
    assert counter.per_title_reads == len(keys)
    assert repo._fs_full_scans == 0


def test_full_load_baseline_and_cache(counted_db):
    """Documents the cost of the full path that serving code must not use."""
    db, counter, _ = counted_db
    repo = _cold(db)
    all_recs = repo.list_all_catalog_records(include_unavailable=True)
    assert len(all_recs) == N_TITLES
    assert counter.shard_doc_reads == CATALOG_SHARD_COUNT
    assert counter.per_title_reads == N_TITLES
    assert counter.total_doc_reads == CATALOG_SHARD_COUNT + N_TITLES
    assert repo._fs_full_scans == 1

    misses, hits = repo._cache_misses, repo._cache_hits
    counter.reset()
    repo.list_all_catalog_records(include_unavailable=True)
    assert counter.total_doc_reads == 0
    assert repo._cache_hits == hits + 1 and repo._cache_misses == misses
    assert repo._fs_full_scans == 1


def test_serving_paths_never_trigger_full_scan_after_full_cache_expiry(counted_db):
    db, counter, records = counted_db
    repo = _cold(db)
    repo.get_catalog_serving_pool()
    repo.resolve_canonical_id("imdb:tt9000001")
    repo.resolve_catalog_record("imdb:tt9000002")
    repo.resolve_catalog_records_batch(["imdb:tt9000004", "imdb:tt9000006"])
    assert repo._fs_full_scans == 0
    assert counter.stream_docs == []
    # serving pool (1) + manifests (8) + point reads (1 + 2)
    assert counter.total_doc_reads == 1 + CATALOG_SHARD_COUNT + 1 + 2


def test_upsert_requires_full_load_documented_baseline(counted_db):
    """upsert rebuilds the persisted serving pool from every record, so it intentionally loads the full catalogue.

    This is cron/admin/ingestion only (passive request-path indexing is opt-in and disabled by default).
    """
    db, counter, records = counted_db
    repo = _cold(db)
    changed = records[0].model_copy(deep=True)
    changed.title = "Budget Title 0 (renamed)"
    repo.upsert_catalog_records([changed])
    assert repo._fs_full_scans == 1
    assert counter.per_title_reads == N_TITLES
    # A second upsert on the same warm instance must not reload.
    counter.reset()
    changed2 = records[1].model_copy(deep=True)
    changed2.title = "Budget Title 1 (renamed)"
    repo.upsert_catalog_records([changed2])
    assert repo._fs_full_scans == 1
    assert counter.per_title_reads == 0
    assert counter.shard_doc_reads == 0


def test_new_title_still_indexable_and_readable_after_upsert(counted_db):
    db, counter, records = counted_db
    repo = _cold(db)
    new = v3_catalog.normalize_subject_to_catalog_record(
        {"subject_id": "bud_new", "title": "Brand New Title", "subject_type": 1, "imdb_id": "tt9999999"}
    )
    assert new is not None
    assert repo.upsert_catalog_records([new]) == 1

    fresh = _cold(db)
    assert fresh.resolve_canonical_id("imdb:tt9999999") == new.canonicalId
    assert fresh.resolve_catalog_record("imdb:tt9999999") is not None
    assert len(fresh.get_catalog_serving_pool()) == N_TITLES + 1
    assert fresh._fs_full_scans == 0
