"""Reproducible benchmark for the passive catalogue index CPU findings.

Measures the per-request CPU cost of `EiV3Repository.upsert_catalog_records`
with Firestore stubbed out, and counts how many times the index rebuild runs.

Usage:
    python scripts/bench_passive_index.py [--records N] [--changed M]

Referenced by docs/performance-spike-and-edge-cache-analysis.md (finding F1).
"""

from __future__ import annotations

import argparse
import random
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ei.v3_repository as repo_module  # noqa: E402
from ei.v3_repository import CatalogRecordV3, CatalogShardV3, EiV3Repository  # noqa: E402

_WORDS = (
    "the quick brown fox jumps over lazy dog cinematic adventure thriller "
    "drama comedy romance mystery"
).split()


def _record(index: int, *, embedding: bool, providers: bool, synopsis: bool, cast: bool, rng: random.Random):
    payload = {
        "canonicalId": f"c{index}",
        "mediaKey": f"mk{index}",
        "providerId": "moviebox",
        "titleId": f"t{index}",
        "title": f"Title Number {index}",
        "normalizedTitle": f"title number {index}",
        "imdbId": f"tt{index:07d}",
        "tmdbId": str(index),
    }
    if synopsis:
        payload["synopsis"] = " ".join(rng.choice(_WORDS) for _ in range(120))
    if cast:
        payload["cast"] = [f"Actor {j} {index}" for j in range(12)]
    if providers:
        payload["providers"] = {
            f"moviebox:{index}": {
                "providerId": "moviebox",
                "providerItemId": str(index),
                "mediaKey": f"mk{index}",
                "confidence": 1.0,
            },
            f"imdb:tt{index:07d}": {
                "providerId": "imdb",
                "providerItemId": f"tt{index:07d}",
                "mediaKey": f"mk{index}",
                "confidence": 0.9,
            },
        }
    if embedding:
        payload["embedding256"] = [round(rng.random(), 6) for _ in range(1536)]
    return CatalogRecordV3(**payload)


def _build_shards(count: int, shards: int, rng: random.Random, **shape):
    built = {}
    per_shard = max(1, count // shards)
    index = 0
    for shard_index in range(shards):
        records = {}
        size = per_shard if shard_index < shards - 1 else count - per_shard * (shards - 1)
        for _ in range(size):
            index += 1
            records[f"c{index}"] = _record(index, rng=rng, **shape)
        built[f"shard_{shard_index:02d}"] = CatalogShardV3(
            shardId=f"shard_{shard_index:02d}", records=records
        )
    return built


def _repository(shards) -> EiV3Repository:
    instance = object.__new__(EiV3Repository)
    instance._catalog_shards = shards
    instance._lock = threading.RLock()
    instance._catalog_cache_exp = time.monotonic() + 9999
    instance._cache_hits = 0
    instance._cache_misses = 0
    instance._fs_reads = 0
    instance._fs_writes = 0
    instance._fs_quota_errors = 0
    instance._fs_full_scans = 0
    instance._manifest_shards = None
    instance._provider_to_canonical = {}
    instance._ext_id_to_canonical = {}
    instance._type_to_canonical = {}
    instance._ext_to_canonical = {}
    instance._require_db = lambda: None
    return instance


def _measure(records: int, changed: int, shape) -> dict:
    rng = random.Random(1234)
    instance = _repository(_build_shards(records, 8, rng, **shape))

    calls = {"count": 0, "cpu_ms": 0.0}
    original = repo_module.EiV3Repository._rebuild_catalog_indexes_locked

    def counted(self):
        started = time.process_time()
        original(self)
        calls["cpu_ms"] += (time.process_time() - started) * 1000
        calls["count"] += 1

    repo_module.EiV3Repository._rebuild_catalog_indexes_locked = counted
    try:
        incoming = [_record(900000 + i, rng=rng, **shape) for i in range(changed)]
        started = time.process_time()
        instance.upsert_catalog_records(incoming)
        total_ms = (time.process_time() - started) * 1000
    finally:
        repo_module.EiV3Repository._rebuild_catalog_indexes_locked = original

    return {
        "rebuild_calls": calls["count"],
        "rebuild_cpu_ms": calls["cpu_ms"],
        "total_cpu_ms": total_ms,
    }


SHAPES = {
    "bare": dict(embedding=False, providers=False, synopsis=False, cast=False),
    "synopsis+cast": dict(embedding=False, providers=True, synopsis=True, cast=True),
    "with-providers": dict(embedding=False, providers=True, synopsis=True, cast=True),
    "full": dict(embedding=True, providers=True, synopsis=True, cast=True),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=int, default=1600)
    parser.add_argument("--changed", type=int, default=24)
    parser.add_argument("--shape", choices=sorted(SHAPES), default="full")
    args = parser.parse_args()

    shape = SHAPES[args.shape]
    print(f"N={args.records} existing records, M={args.changed} changed, shape={args.shape}")
    print(f"{'N':>6} {'M':>4} {'rebuilds':>9} {'rebuild ms':>11} {'total ms':>10}")
    for records in (args.records // 4, args.records // 2, args.records, args.records * 2):
        result = _measure(records, args.changed, shape)
        print(
            f"{records:>6} {args.changed:>4} {result['rebuild_calls']:>9} "
            f"{result['rebuild_cpu_ms']:>11.1f} {result['total_cpu_ms']:>10.1f}"
        )
    print("\nrebuild invocations should equal M+1 (one per changed record plus a final one).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
