# Remediation implementation review

Reviewed main at 2fb61d9 (2026-12-07), following PR #2 and PR #3. Documentation-only review; application code unchanged.

## Actionable findings

### R1 — Legitimate provider updates discarded (high; reproduced)

`ei/v3_repository.py:1458-1486,1584-1596`: the new provider comparison ignores not only lastVerifiedAtMs jitter but also detailPath and dubs (model: ei/v3_models.py:284-301). The merge explicitly updates both at ei/v3_repository.py:1255-1262. A provider-only update with unchanged metadataVersion is discarded.

Compare all provider fields except lastVerifiedAtMs; apply the timestamp threshold separately. Test each omitted field independently, unchanged records and timestamp differences below/at/above 24 hours.

### R2 — Incremental indexes differ from full rebuild (high; reproduced)

`ei/v3_repository.py:1607-1626` omits lookup keys produced by the full rebuild at 834-860: providerId/titleId, provider presence mediaKey and colon-containing provider map keys. Obsolete keys can also remain after updates.

Use a shared key extraction helper; maintain additions and removals with collision semantics equivalent to a rebuild. A once-per-batch rebuild is a conservative interim option. Test incremental versus rebuilt maps, canonical upgrades, aliases and intra-batch deduplication.

### R3 — SingleFlight fatal exception regression (medium-high; source verified)

Commit 7d6e577 distinguished fatal BaseException from ordinary Exception. Refactor 1c9daf7 restores propagation of the leader's BaseException into followers (singleflight.py:36-47). Preserve leader semantics, wake every follower, translate fatal exceptions to an ordinary follower error, and test concurrent success/failure and subsequent retry.

### R4 — Privileged authentication fallback remains (high, conditional)

The fallback identified in the original audit remains in security.py:151-153 and is used by diagnostics and release webhook authentication. Require separate privileged credentials and coordinate deployment configuration before removing the fallback. Firebase config administrator authentication is separate (config/auth.py:require_admin_auth); do not generalize this finding to Firebase-protected routes. Production environment configuration was not inspected.

### R5 — Notification atomicity improved, conflict handling incomplete (medium)

notifications_intel/repository.py:487-516,551-618 now commits markers and rollups together on the normal batch.create path. Concurrent create conflicts abort the whole batch without a bounded re-read/retry. The batch.set compatibility path loses create-only semantics; the eager fallback is not atomic and best-effort cleanup may fail.

Remove unsafe fallbacks for supported production SDKs. On conflict, rebuild the remaining batch. Test overlapping batches, ambiguous commit outcomes, failure/retry and cache updates only after commit.

### R6 — CPU measurement not request-isolated (medium)

api.py:235-258,295-306: the CPU header still measures up to response start. Full ASGI CPU is logged separately; process_time measures all process threads, so concurrent work contaminates attribution. The post-response-start interval includes body transmission as well as background work. Keep distinct metric names; instrument individual synchronous stages using thread_time where appropriate and compare aggregate CPU to production telemetry.

## Fixes worth preserving

- H-06: bounded home cache retains raw objects and verifies identity, preventing ID reuse without expensive hashing.
- H-08: TTS cache TTL and model-aware key; add targeted expiration/model-change coverage.
- M-02: bounded notification seen cache avoids wholesale eviction.
- H-02/H-03: old interactive dashboard removed in 037a305.
- F1/F3: copy-on-write, incremental indexes (subject to R1/R2), persisted serving pool reduce CPU/read amplification. Cold serving pool is bounded and not equivalent to the full warm catalogue; verify recommendation consistency.
- F7/F10: policy cache and ASGI consolidation; validate maintenance behavior.
- F8: TTS gzip exemption; measure bandwidth/CPU tradeoff on actual PCM responses.
- Passive indexing defaults off on Vercel (ei/v3_catalog.py:825-855); validate catalogue freshness and ingestion ownership.

## Verification

Using EiV3Repository with Firestore disabled:
1. Insert a CatalogRecordV3 with canonicalId moviebox:1 and a ProviderPresenceV3 whose mediaKey is moviebox:alias. Insert returns 1; provider alias lookup returns None (expected moviebox:1).
2. Deep-copy the record, change provider detailPath from old to new and set dubs to [{"lang":"en"}], keeping metadataVersion unchanged. Upsert returns 0 (expected 1); _providers_substantively_equal returns True (expected False).

Existing targeted tests: python -m pytest -q tests/test_quota_remediation.py tests/test_firestore_quota_optimizations.py tests/test_perf_optimizations.py tests/test_tts.py tests/test_notification_intelligence.py

Result: 26 passed, 1 warning in 3.21s. Full suite and live production Firestore were not tested at the reviewed revision.

## Recommended order

1. Coordinate privileged credential hardening; fix R1/R2 with regression tests.
2. Restore SingleFlight exception handling; harden notification concurrency.
3. Verify catalogue freshness and per-stage CPU attribution.
4. Evaluate edge offload based on measured stage cost. Preserve authentication and maintenance policy; no shared caching of authenticated responses without explicit security design.
