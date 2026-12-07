"""Reproducible checks for the catalogue index regressions in the passive-index fix.

The performance remediation replaced a full index rebuild with copy-on-write shards
plus incremental, O(1) index maintenance (commit 0052f88). Two properties of the
replacement are not equivalent to the rebuild it replaced, and one pre-existing
comparison drops provider fields.

Checks
------
R1  A provider update that changes only `detailPath` or `dubs` is discarded.
R2  The incrementally-maintained provider->canonical map differs from the map a
    full rebuild produces.
R2b Obsolete lookup keys are never removed when a record's keys change.

Every key form used below is deliberately distinct so each one is individually
observable in the map.

Usage:
    python scripts/verify_catalog_index_regressions.py

Exits non-zero if any check fails, so it can be used as a regression gate.

Referenced by docs/performance-spike-and-edge-cache-analysis.md (section 0).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ei.v3_repository import CatalogRecordV3, EiV3Repository  # noqa: E402

CANONICAL_ID = "moviebox:1"

# Distinct values, one per lookup-key form the full rebuild emits:
#   rec.mediaKey                              -> "REC_MK"
#   f"{rec.providerId}:{rec.titleId}"         -> "moviebox:TITLE1"
#   f"{pval.providerId}:{pval.providerItemId}"-> "imdb:ITEM9"
#   pval.mediaKey                             -> "PROV_MK"
#   pkey when ":" in pkey                     -> "imdb:tt9"
REC_MEDIA_KEY = "REC_MK"
PROVIDER_MAP_KEY = "imdb:tt9"
PROVIDER_MEDIA_KEY = "PROV_MK"


def _repo() -> EiV3Repository:
    repo = EiV3Repository()
    repo._require_db = lambda: None  # type: ignore[method-assign]
    return repo


def _record() -> CatalogRecordV3:
    return CatalogRecordV3(
        canonicalId=CANONICAL_ID,
        mediaKey=REC_MEDIA_KEY,
        providerId="moviebox",
        titleId="TITLE1",
        title="Some Movie",
        normalizedTitle="some movie",
        releaseYear=2020,
        imdbId="tt0000001",
        providers={
            PROVIDER_MAP_KEY: {
                "providerId": "imdb",
                "providerItemId": "ITEM9",
                "mediaKey": PROVIDER_MEDIA_KEY,
                "detailPath": "/movie/old",
                "dubs": [],
            },
        },
    )


def _stored(repo: EiV3Repository, canonical_id: str = CANONICAL_ID):
    for shard in repo._catalog_shards.values():
        if canonical_id in shard.records:
            return shard.records[canonical_id]
    return None


def check_r1() -> list[str]:
    """Provider updates touching only detailPath / dubs must not be discarded."""
    failures = []
    print("R1 — provider-only update changing detailPath / dubs is discarded")
    for field, value in (("detailPath", "/movie/new"), ("dubs", [{"lang": "en"}])):
        repo = _repo()
        repo.upsert_catalog_records([_record()])

        changed = _record()
        providers = dict(changed.providers)
        providers[PROVIDER_MAP_KEY] = providers[PROVIDER_MAP_KEY].model_copy(update={field: value})
        changed = changed.model_copy(update={"providers": providers})

        upserted = repo.upsert_catalog_records([changed])
        stored = _stored(repo)
        stored_value = getattr(stored.providers[PROVIDER_MAP_KEY], field) if stored else None

        ok = upserted == 1 and stored_value == value
        print(
            f"  {field:11s} upsert returned {upserted} (expected 1); "
            f"stored {field}={stored_value!r} (expected {value!r}) -> {'PASS' if ok else 'FAIL'}"
        )
        if not ok:
            failures.append(f"R1: {field} update was discarded")
    return failures


def check_r2() -> list[str]:
    """The incrementally-maintained map must match what a full rebuild produces."""
    failures = []
    print()
    print("R2 — incremental provider->canonical map differs from a full rebuild")
    repo = _repo()
    repo.upsert_catalog_records([_record()])
    incremental = dict(repo._provider_to_canonical)

    repo._rebuild_catalog_indexes_locked()
    rebuilt = dict(repo._provider_to_canonical)

    missing = {k: v for k, v in rebuilt.items() if incremental.get(k) != v}
    extra = {k: v for k, v in incremental.items() if k not in rebuilt}

    print(f"  rebuild produces {len(rebuilt)} key(s): {sorted(rebuilt)}")
    print(f"  incremental produces {len(incremental)} key(s): {sorted(incremental)}")
    for key, value in sorted(missing.items()):
        print(f"  MISSING after incremental update: {key!r} -> {value!r}")
    for key, value in sorted(extra.items()):
        print(f"  EXTRA after incremental update:   {key!r} -> {value!r}")
    print(f"  -> {'PASS' if not missing and not extra else 'FAIL'}")

    if missing or extra:
        failures.append(
            "R2: incremental index != full rebuild "
            f"(missing={sorted(missing)}, extra={sorted(extra)})"
        )
    return failures


def check_r2b() -> list[str]:
    """Changing a record's mediaKey must retire the old lookup key."""
    failures = []
    print()
    print("R2b — obsolete lookup keys are not removed on update")
    repo = _repo()
    repo.upsert_catalog_records([_record()])
    changed = _record().model_copy(update={"mediaKey": REC_MEDIA_KEY + "_RENAMED"})
    repo.upsert_catalog_records([changed])
    after = dict(repo._provider_to_canonical)

    stale_present = REC_MEDIA_KEY in after
    new_present = REC_MEDIA_KEY + "_RENAMED" in after
    print(f"  stale key {REC_MEDIA_KEY!r} still present: {stale_present}")
    print(f"  new key {REC_MEDIA_KEY + '_RENAMED'!r} present: {new_present}")
    print(f"  -> {'FAIL' if stale_present or not new_present else 'PASS'}")

    if stale_present or not new_present:
        failures.append(
            "R2b: obsolete lookup key retained "
            f"(stale_present={stale_present}, new_present={new_present})"
        )
    return failures


def main() -> int:
    failures = check_r1() + check_r2() + check_r2b()
    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED:")
        for line in failures:
            print(f"  - {line}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
