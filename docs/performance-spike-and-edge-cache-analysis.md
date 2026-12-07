# Performance Spike & Edge-Cache Analysis

**Status:** Research / technical design (RTDD) — no application code changed
**Date:** 2026-12-06 (published) · 2026-12-07 (resolution status added)
**Scope:** Vercel Fluid Active CPU overage, Firestore read/write spike, and whether Cloudflare Workers should be introduced in front of the API.
**Baseline commit:** `6da5d6a` (main)
**Re-verified against:** `main` @ `2fb61d9` — see §0 for which findings are now closed
**Companion docs:** `docs/agent-remediation-audit.md`, `docs/ei-v3-architecture.md`, `docs/remote-control-plane.md`

> **Update 2026-12-07:** the audit's findings **C-02, M-02, H-06, H-07, H-08** were
> resolved by the maintainer in `7d6e577` (`fix(audit): resolve PR #2 C-02, M-02, H-06,
> H-07, H-08`), touching `ai/tts.py`, `api.py`, and
> `notifications_intel/repository.py`. The other 37 audit findings are **not recorded
> as resolved** — `7d6e577` is the only commit since the audit that claims to close
> findings by ID.

> **Read §0 first.** This document was published against baseline `6da5d6a`. The
> maintainer subsequently landed remediation on `main`; of the twelve findings
> below, **four are FIXED, one is FIXED for CPU but carries three reproduced
> correctness gaps, and one is MITIGATED**. The measured per-request CPU cost has
> fallen by roughly **95 %**. The remaining six are marked **OPEN** in §0 and are
> unchanged by that work.
>
> **Read the "Correctness gaps in the F1 fix" subsection of §0 before switching the
> passive catalogue index back on.**

---

## 0. Resolution status (post-publication update, 2026-12-07)

Every finding was re-verified against `main` @ `2fb61d9`.

| ID | Finding | Status on `main` @ `2fb61d9` | Landed in |
|----|---------|----------------------------|-----------|
| F1 | Triple shard deep copy + O(N × M) index rebuild | **FIXED for CPU** — but the replacement index maintenance has 3 correctness gaps (see below) | `0052f88`, `7cc4be9` |
| F2 | Background-task CPU invisible to the CPU header | **FIXED** (observability) | `0052f88`, `fd0193b` |
| F3 | Cold-start 8-shard catalog scan | **FIXED** | `61b48d0`, `88701dd`, `6f01513` |
| F4 | Catalogue responses `private` → never CDN-cached | **OPEN** | — |
| F5 | Per-user response headers on user-independent bodies | **OPEN** | — |
| F6 | A CDN cache hit bypasses `require_api_auth` | **OPEN** (needs a product decision) | — |
| F7 | Maintenance-mode Firestore read on every request | **MITIGATED** | `fd0193b`, `037a305` |
| F8 | GZip compresses multi-MB TTS audio | **FIXED** | `0052f88` |
| F9 | Per-process caches are useless across Vercel isolates | **OPEN** | — |
| F10 | Middleware stack order effects | **FIXED** | `fd0193b` |
| F11 | Signed stream fetch probes 7 external domains sequentially | **OPEN** | — |
| F12 | Direct Gemini egress bypasses the gateway budget gate | **OPEN** | — |

### Measured before/after

Same benchmark (`scripts/bench_passive_index.py`), N = 1,600 records, M = 24 changed,
`full` shape (1536-d embedding, provider maps, synopsis), real repository classes:

| Tree | rebuild invocations | CPU inside rebuild | Total request CPU |
|------|--------------------|-------------------|-------------------|
| `6da5d6a` (published baseline) | 25 (= M + 1) | 141.5 ms | **3,107 ms** |
| `2fb61d9` (`main`) | **0** | 0.0 ms | **143 ms** |

**≈ 22× faster — about 95 % less CPU per catalogue request.** Reproduced across three
consecutive runs (146.2 / 142.0 / 141.6 ms).

The cost is now also **flat in N**, which is the more important result — the O(N × M)
term is gone entirely:

| N (M = 24) | `6da5d6a` | `2fb61d9` |
|-----------|-----------|-----------|
| 400 | 741 ms | 88 ms |
| 800 | 1,525 ms | 88 ms |
| 1,600 | 3,107 ms | 143 ms |
| 3,200 | 6,531 ms | 93 ms |

### How each closed finding was fixed

- **F1 — fixed for CPU.** `upsert_catalog_records` now uses **copy-on-write per shard**
  (`_cow_shard`) instead of deep-copying all eight shards three times, and the index
  maps are maintained **incrementally, O(1) per record**, inside the loop. A full
  `_rebuild_catalog_indexes_locked()` now runs only when `removed_records` is non-empty
  — i.e. only when stale or duplicate keys were genuinely deleted and the maps cannot
  be maintained incrementally. `shards_snapshot = shards` (no third copy), and
  `_load_catalog_shards()` returns a shallow `dict(...)` view.
  Separately, `7cc4be9` makes the passive index **default OFF on Vercel**
  (`_is_passive_catalog_index_disabled`), with `LATERBOX_ENABLE_PASSIVE_CATALOG_INDEX`
  as the opt-in and the existing `LATERBOX_DISABLE_PASSIVE_CATALOG_INDEX` kill-switch
  retained. This covers recommendation 3 of §1 as well as 1 and 2.
- **F2 — fixed for observability.** The four stacked `BaseHTTPMiddleware` layers were
  replaced by a single **pure-ASGI** `_LaterboxRequestMiddleware`. Because the ASGI
  call now encloses the background task, the middleware can measure `total_cpu_ms`
  across the *whole* invocation and log `bg_cpu_ms` separately
  (`api.py:296-305`). The `X-Laterbox-Cpu-Ms` header itself still reports
  response-phase CPU by design; the previously invisible background cost is now
  emitted as a `[diag] … bg_cpu_ms=…` log line whenever it exceeds 1 ms.
- **F3 — fixed.** The cold path now reads a single pre-built `serving_pool` document
  (`get_catalog_serving_pool`, `ei/v3_repository.py:1857`) instead of streaming every
  per-title document across all eight shards, with a one-time bootstrap fallback.
  A shared quota circuit breaker and `429 Retry-After` responses were added alongside
  (`88701dd`, `6f01513`).
- **F7 — mitigated (with a caveat).** The middleware never performs blocking I/O on
  the event loop: it calls `config_service.get_active_maintenance_if_configured()`
  through `asyncio.to_thread` (`api.py:268-278`), and that function reads the
  process-local `_published_cache` through `get_published_policy_cached()`
  (`config/service.py:249`) — 60 s TTL, 120 s hard cap, stale-while-revalidate
  refresh. So the Firestore read frequency is still ~1 per 60 s **per isolate**, not
  per request, and the original claim ("a read on every non-exempt request") was
  already an overstatement at baseline.
  *Caveat:* `fd0193b` added a RAM-only fast path, `try_get_active_maintenance_nonblocking`,
  which the later dedupe refactor `037a305` removed as a redundant wrapper. The
  middleware's `getattr(..., None)` probe for it is now dead (`api.py:268`), so every
  request pays a thread-pool hop instead of an inline RAM read. The Firestore read
  frequency is unchanged; the per-request overhead is marginally higher than it was
  under `fd0193b`.
- **F8 — fixed.** `_SelectiveGZipMiddleware` (`api.py:154-172`) skips the
  `/api/assistant/tts` prefix, so multi-MB base64 audio is no longer GZipped.
- **F10 — fixed.** The middleware stack is now three layers, all verified on `main` by
  printing `app.user_middleware` (Starlette **prepends**, so the *last* `add_middleware`
  call is the *outermost*):

  ```
  0  _LaterboxRequestMiddleware  (outermost — pure ASGI; request-id, security headers,
                                  route telemetry, CPU diagnostics, non-blocking
                                  maintenance check)
  1  _SelectiveGZipMiddleware    (skips /api/assistant/tts)
  2  CORSMiddleware              (innermost)
  ```

  This ordering is what makes the other fixes work: because the pure-ASGI middleware is
  the **outermost** layer, its CPU window encloses GZip, the maintenance check, and the
  background task — the three places the baseline stack leaked cost.

### Correctness gaps in the F1 fix — reproduced, not inferred

The performance fix is real and the numbers above are solid. But the fix did not just
*move* the rebuild — it **replaced** it with incremental, O(1) index maintenance, and
that replacement is not equivalent to the rebuild it replaced. Three gaps were found
and **independently reproduced** against `main` @ `2fb61d9` with
`scripts/verify_catalog_index_regressions.py` (added with this update; exits non-zero
on failure). The same gaps are reported independently in PR #4 as R1/R2.

| # | Gap | Reproduced symptom |
|---|-----|--------------------|
| R1 | `_providers_substantively_equal` (`ei/v3_repository.py:1458-1486`) compares 12 provider fields but **not `detailPath` or `dubs`** — both exist on `ProviderPresenceV3` (`ei/v3_models.py:290,301`) and `_merge_provider_presence` updates both (`:1255-1262`). | An upsert that changes *only* `detailPath` or *only* `dubs` returns **0** and the stored record keeps the old value. The update is **silently discarded**. |
| R2 | The incremental rule (`ei/v3_repository.py:1607-1618`) emits only `rec.mediaKey` and `f"{pval.providerId}:{pval.providerItemId}"`. The full rebuild (`:834-860`) emits **five** forms. | For one record the rebuild produces 5 provider-map keys and the incremental path produces 3. **`pval.mediaKey`** and the **colon-containing provider map key** are never produced by the incremental path. |
| R2b | The incremental path only ever *adds* keys; it never removes them. | After a record's `mediaKey` changes, the **old key still resolves** and the new key is **never added**. |

Reproduction output on `main` @ `2fb61d9`:

```
R1 — provider-only update changing detailPath / dubs is discarded
  detailPath  upsert returned 0 (expected 1); stored detailPath='/movie/old' (expected '/movie/new') -> FAIL
  dubs        upsert returned 0 (expected 1); stored dubs=[] (expected [{'lang': 'en'}]) -> FAIL

R2 — incremental provider->canonical map differs from a full rebuild
  rebuild produces 5 key(s): ['PROV_MK', 'REC_MK', 'imdb:ITEM9', 'imdb:tt9', 'moviebox:TITLE1']
  incremental produces 3 key(s): ['REC_MK', 'imdb:ITEM9', 'moviebox:TITLE1']
  MISSING after incremental update: 'PROV_MK' -> 'moviebox:1'
  MISSING after incremental update: 'imdb:tt9' -> 'moviebox:1'
  -> FAIL

R2b — obsolete lookup keys are not removed on update
  stale key 'REC_MK' still present: True
  new key 'REC_MK_RENAMED' present: False
  -> FAIL
```

One nuance on R2: the rebuild's `f"{rec.providerId}:{rec.titleId}"` form *appears* in
the incremental map, but only **incidentally** — `CatalogRecordV3`'s
`_populate_canonical_defaults` validator (`ei/v3_models.py:392-424`) synthesises a
provider entry for the record's own `providerId`, and the incremental loop then
derives the same string from that entry. It is a different mechanism, and it does not
hold when `titleId` changes without the provider entry changing.

**Practical impact.** A provider-only update is dropped (R1), so catalogue records
keep stale `detailPath` and dub lists; and two classes of provider lookup stop
resolving after an incremental upsert (R2), while stale lookups keep resolving and
can point at a record that no longer owns the key (R2b). These are correctness
regressions introduced by the performance fix, so they belong at the **top** of the
remaining work — ahead of the caching and cost items below.

**Conservative interim option.** A single rebuild per batch (not per record) restores
index equivalence at O(N) per batch instead of O(N × M), which still captures almost
all of the measured win: the deep copies were ~95 % of the cost, and the rebuild term
was ~5 %. The remaining risk is that the passive index is **default off on Vercel**
(`7cc4be9`), so the catalogue may not be repopulated or reconciled by the incremental
path at all until it is switched back on.

### What remains, in priority order

The **origin cost** that caused the spike is now largely gone, so the remaining
work is no longer about survival and is about **correctness and cost efficiency**:

1. **R1 + R2 + R2b — correctness regressions introduced by the F1 fix.** Reproduced
   above and covered by `scripts/verify_catalog_index_regressions.py`. These are
   **correctness** bugs, not optimisation opportunities, and they outrank everything
   else on this list: a provider update is silently dropped, provider lookups stop
   resolving, and stale lookups keep resolving. Fix R1 and R2 with regression tests
   before switching the passive index back on.
2. **F4 + F5 + F6 (one decision, not three).** The CDN is still unused, because the
   responses are still `private` and still carry per-user headers. Enabling
   `Vercel-CDN-Cache-Control` is now a *cost* decision rather than a *survival* one:
   with the origin cheap, a cache hit saves less than it used to. It should be
   re-evaluated against current numbers before doing the work.
3. **F12 — direct Gemini egress bypasses the gateway budget gate** (`ai/titles.py`,
   `ai/tts.py`). This is the largest remaining *unbounded* cost, and unlike F9 it is
   not bounded by a TTL or a cache.
4. **F9 — per-isolate caches.** The passive index is now off by default on Vercel, but
   the read-side caches (`_home_cache`, `_catalogue_cache`, …) are still process-local,
   so every cold isolate still re-pays upstream work.
5. **F11 — 7-domain sequential probe.** Unchanged; worth a look only if the
   upstream domain list is churning.

**Cloudflare Workers: the conclusion has not changed.** The §5 assessment was written
against an origin that burned 3.1 s of CPU per catalogue request. That origin no
longer exists, so the remaining argument for an edge tier (edge-side authentication
plus shared caching, §F6) is now weaker still. The recommendation stands — **do not add
Cloudflare Workers to solve the CPU spike**; revisit only if F6 is decided against.

---

## 1. Executive summary

> **Note (2026-12-07).** This summary describes the system **at baseline `6da5d6a`**,
> where the defect was live and the origin burned 0.5–3.1 s of CPU per catalogue
> request. That has since been remediated: the passive index is now default-off on
> Vercel, the shard deep copies and the O(N × M) rebuild are gone, and the measured
> cost is **~144 ms**. **§0** has the per-finding status and the before/after
> measurements. Read this summary for the causal analysis; read §0 for the current
> state.

The two observed spikes — Vercel Fluid Active CPU at **4h 50m against a 4h quota**, and Firestore **51K reads / 8.4K writes per week** — are not caused by traffic growth. They are caused by a single code path that runs on **every catalogue request** and does far more work than it needs to:

`api.py` enqueues `ei_v3_catalog.index_upstream_payload_safely(...)` as a `BackgroundTask` on `/search`, `/detail`, `/movies`, `/tv-series`, and `/home`. That helper calls `upsert_catalog_records`, which:

1. deep-copies **all eight catalogue shards** up to **three times** per invocation, and
2. calls `_rebuild_catalog_indexes_locked()` **inside** the per-record loop, making the index rebuild **O(N × M)** for N catalogue records and M changed records.

A benchmark using the repository's own classes at N = 1,600 records and M = 24 changed records measures **≈ 2.9 seconds of CPU per catalogue request** with fully-populated records (1536-dimension embedding, provider maps, synopsis), or **≈ 0.5 s** with minimal records. The cost is dominated by **three full deep copies of all eight catalogue shards**, with the in-loop index rebuild adding an **O(N × M)** term on top. That work is invisible to the `X-Laterbox-Cpu-Ms` diagnostic header, because Starlette runs `BackgroundTasks` **after** the response is sent — outside the middleware's measurement window but **inside the same billed function invocation**. A clean reproduction on this machine shows the header reporting **0.92 ms** while the same request actually consumes **696.7 ms** of process CPU.

Separately, every catalogue response is marked `Cache-Control: private`, so it has never been stored by the Vercel CDN. On a cache miss — which is every request today — the full origin cost above is paid again. The responses are, in fact, **user-independent** at the body level, so they *could* be shared-engine cached, but three per-user response headers (`X-Laterbox-User-Kind`, `X-Laterbox-Auth-Path`, `Deprecation`) and the `require_api_auth` gate make naive CDN caching unsafe without changes.

### Recommendation (ordered)

| # | Action | Impact | Risk |
|---|--------|--------|------|
| 1 | Eliminate the three redundant shard deep copies (return read-only views; copy only changed records) | Removes **~85 %** of measured per-request CPU — the single highest-leverage fix | Low–medium |
| 2 | Move `_rebuild_catalog_indexes_locked()` out of the per-record loop; rebuild once per batch | Removes the O(N·M) term (25 rebuilds → 2 at M=24) | Low |
| 3 | Move the passive index off the request path entirely (queue/cron), or disable it via the existing `LATERBOX_DISABLE_PASSIVE_CATALOG_INDEX` switch while (1)/(2) land | Removes Firestore read amplification and background CPU from the hot path | Medium (catalogue freshness) |
| 4 | Fix `X-Laterbox-Cpu-Ms` to include background-task CPU (measure wall+CPU across the full ASGI call, or instrument the task) | Restores observability; without it the spike is undiagnosable in production | Low |
| 5 | Decide on CDN caching deliberately: normalize per-user headers, then add `Vercel-CDN-Cache-Control` and verify with `x-vercel-cache` | Cuts invocations and cost roughly proportional to hit rate | Medium–high (auth semantics) |
| 6 | **Only then** evaluate Cloudflare Workers if edge authentication is genuinely required | Adds a vendor; solves a problem (edge auth) that Vercel CDN cannot | High |

**Cloudflare Workers is not the first move.** It cannot fix an O(N·M) loop or a triple deep copy; those run inside the origin on a cache miss regardless of what sits in front. Cloudflare becomes the right answer only if you need *edge-side authentication plus shared caching*, which Vercel's CDN cannot express safely for this auth model. That assessment is in §5.

---

## 2. Certainty taxonomy

Every claim below carries one of:

- **Verified** — directly observed: read from the cited source line, executed, or measured on this machine.
- **Strong inference** — follows from verified code/document behaviour plus one well-established mechanism, but the end-to-end effect was not observed live.
- **Plausible** — consistent with evidence; a competing explanation is not excluded.
- **Speculative** — hypothesis to test; no direct evidence yet.

Where a claim depends on production telemetry that this environment cannot reach, that is stated explicitly (§7).

---

## 3. Evidence inventory

| Source | What it establishes | Certainty |
|--------|--------------------|-----------|
| `api.py`, `ei/`, `security.py`, `config/`, `gateway/`, `ai/` at `6da5d6a` | Code-level mechanics of every claim about behaviour | Verified (line-cited) |
| Repository classes executed in `/tmp/opencode/lb-venv` | CPU cost of `_load_catalog_shards` / `upsert_catalog_records` | Verified (measured) |
| FastAPI/Starlette reproduction on this machine | `BackgroundTasks` CPU excluded from middleware timing | Verified (measured) |
| Firestore usage screenshot (Firebase console, Nov 27–Dec 3) | Reads 51K (+302.6%), writes 8.4K (+175%) | Verified (user-supplied image) |
| Vercel usage screenshot | Fluid Active CPU 4h 50m vs 4h quota; `laterbox-moviebox-api` 3h 51m | Verified (user-supplied image) |
| Official Vercel docs | CDN cache criteria, `Vercel-CDN-Cache-Control` precedence, `x-vercel-cache` | Verified (docs) |
| Official Cloudflare docs | Workers Caching, CF for SaaS, Custom Domain constraints, KV/Queues/R2 limits | Verified (docs) |
| DNS resolution of `laterbox.xyz` | NS = Namecheap; `api.laterbox.xyz` → Vercel CNAME | Verified (`dig`) |
| `git log` / `git blame` | When `Cache-Control: private` was introduced (`fa1046b`, 2026-11-26) | Verified |

---

## 4. Spike attribution

### F1 — The passive catalog index is O(N × M) and deep-copies all shards three times — **Verified** · **CPU FIXED on `main` (`0052f88`, `7cc4be9`)**, with 3 correctness gaps in the replacement index maintenance

> **Resolution (§0).** The CPU defect is fixed: copy-on-write per shard, incremental
> O(1) index maintenance, full rebuild only on actual removals, and the passive index
> is now default-off on Vercel. Measured **3,107 ms → 143 ms** at
> N = 1,600 / M = 24 / full shape, and the cost is now flat in N.
>
> **However**, the incremental index maintenance is *not* equivalent to the rebuild it
> replaced, and a provider-field comparison drops two fields. Three gaps (R1, R2, R2b)
> were reproduced against `main` @ `2fb61d9` — see "Correctness gaps in the F1 fix"
> in §0. Treat F1 as **closed for performance, open for correctness**.
> The analysis below is preserved as the record of the defect **at baseline `6da5d6a`**;
> the cited line numbers refer to that tree.

**Mechanism.** Five catalogue GET handlers enqueue a background index task:

```
api.py:3561   /search            background_tasks.add_task(ei_v3_catalog.index_upstream_payload_safely, {"items": results})
api.py:3703   /detail/{id}       background_tasks.add_task(ei_v3_catalog.index_upstream_payload_safely, details)
api.py:4613   /movies            background_tasks.add_task(ei_v3_catalog.index_upstream_payload_safely, payload)
api.py:4640   /tv-series         background_tasks.add_task(ei_v3_catalog.index_upstream_payload_safely, payload)
api.py:4744   /home              background_tasks.add_task(ei_v3_catalog.index_upstream_payload_safely, filtered)
```

The helper (`ei/v3_catalog.py:825`) extracts records (`:831`), computes a SHA-256 signature over every record (`:834-835`) — **before** consulting the cooldown — checks a process-local cooldown (`:804-805`, default 900 s, max 512 entries), then calls `upsert_catalog_records` (`:846`).

Inside `upsert_catalog_records` (`ei/v3_repository.py:1431`):

```
:1435   shards = self._load_catalog_shards()                      # → deep copy #1 (see below)
:1443   shards = {k: v.model_copy(deep=True) for k, v in (...)}   # → deep copy #2 (all 8 shards)
:1444   for rec in records:                                       # ── per-record loop ──
:1532       self._rebuild_catalog_indexes_locked()                # ← INSIDE THE LOOP, walks all shards × all records
:1536   shards_snapshot = {k: v.model_copy(deep=True) ...}        # → deep copy #3 (all 8 shards)
```

`_rebuild_catalog_indexes_locked` (`ei/v3_repository.py:831`) iterates `self._catalog_shards.values()` → `shard.records.items()` and rebuilds four lookup maps (`prov_map`, `ext_map`, `ty_map`, …). Called once per changed record, total work is **O(N × M)**.

`_load_catalog_shards` (`ei/v3_repository.py:1001`) also deep-copies on the **cache-hit** path:

```
:1001   def _load_catalog_shards(self):
:1004       if self._catalog_shards and now < self._catalog_cache_exp:
:1005           self._cache_hits += 1
:1006           return {k: v.model_copy(deep=True) for k, v in self._catalog_shards.items()}   # ← copy #1
```

and again on the miss path at `:1065` after rebuilding.

**Measured cost.** Instrumented `upsert_catalog_records` with the repository's own classes (see §8). N = 1,600 records, M = 24 changed records:

| Component | CPU | Share |
|-----------|-----|-------|
| `_load_catalog_shards()` cache-hit deep copy (`:1006`) | 930.8 ms | 31 % |
| deep copy at `:1443` | 992.7 ms | 33 % |
| `_rebuild_catalog_indexes_locked()` × 24 (`:1532`) | 145.6 ms | 5 % |
| snapshot deep copy at `:1536` | 922.5 ms | 31 % |
| **Total per catalogue request** | **≈ 2,992 ms** | |

**The deep copies dominate (~95 %), not the rebuild.** The rebuild is the *algorithmic* defect (it scales as O(N × M)); the deep copies are the *constant-factor* defect (they scale as O(N) but with a very large constant, because each record carries a 1536-float embedding plus provider maps and free-text fields, and Pydantic's `model_copy(deep=True)` walks every one of them).

**The number depends heavily on how fully-populated the records are.** Same N and M, varying only the record shape:

| Record shape | load copy | copy `:1443` | rebuild ×24 | copy `:1536` | **Total** |
|--------------|-----------|--------------|-------------|--------------|-----------|
| bare (ids/titles only) | 130.4 ms | 155.2 ms | 80.6 ms | 127.1 ms | **493 ms** |
| + synopsis & cast | 188.1 ms | 223.9 ms | 142.0 ms | 235.4 ms | **789 ms** |
| + provider maps | 235.8 ms | 186.0 ms | 159.9 ms | 231.0 ms | **813 ms** |
| full (with 1536-d embedding) | 930.8 ms | 992.7 ms | 145.6 ms | 922.5 ms | **2,992 ms** |

So the honest range is **0.5–3.1 seconds of CPU per catalogue request**, determined by the enrichment level of the catalogue. The fully-enriched case is the realistic steady state for a catalogue that has been running the passive index for weeks. (The bare shape reproduces at 538 ms end-to-end via `scripts/bench_passive_index.py --shape bare`.)

**Verified O(N × M) proof.** Counting actual invocations of `_rebuild_catalog_indexes_locked` during a real `upsert_catalog_records` call (patched at the class level, counted):

| N | M | rebuild invocations | CPU inside rebuild | Total request CPU |
|---|---|--------------------|--------------------|-------------------|
| 400 | 24 | 25 (= 24 in-loop + 1 final) | 28.9 ms | 742 ms |
| 800 | 24 | 25 | 65.1 ms | 1,519 ms |
| 1,600 | 24 | 25 | 175.9 ms | 3,138 ms |
| 3,200 | 24 | 25 | 371.0 ms | 6,477 ms |

The invocation count is always **M + 1** — one rebuild per changed record plus a final one — while each rebuild's own cost grows linearly with N. That is the definition of **O(N × M)**. Note the rebuild cost alone doubles from N=400 to N=1600 and triples again by N=3200; total request cost tracks the deep copies.

Sweeping M at N = 1,600 (full shape) shows the same structure — the rebuild term grows linearly with M while the fixed deep-copy cost dominates:

| M | rebuild invocations | CPU inside rebuild | Total request CPU |
|---|--------------------|--------------------|-------------------|
| 1 | 2 | 14.6 ms | 2,901 ms |
| 6 | 7 | 39.1 ms | 2,980 ms |
| 12 | 13 | 68.3 ms | 2,976 ms |
| 24 | 25 | 167.3 ms | 3,089 ms |
| 48 | 49 | 344.9 ms | 3,334 ms |

**Impact.** Every catalogue request — including requests whose payload the cooldown would otherwise skip — pays the SHA-256 signature pass and, on any cache miss or cooldown expiry, the full upsert. At the measured 0.5–3.1 s CPU per request, roughly **4,600–58,000 catalogue requests exhaust the 4-hour monthly quota**. The observed overage (50 minutes) is squarely inside that band.

**Fix, in order of measured value.** (a) Return read-only references from `_load_catalog_shards()` and copy only the records actually mutated — removes ~95 % of the cost. (b) Rebuild once after the loop, and only when `dirty_shards` is non-empty — removes the O(N·M) term. Both are contained changes; existing tests already cover `upsert_catalog_records`.

### F2 — Background-task CPU is invisible to `X-Laterbox-Cpu-Ms` — **Verified** · **FIXED on `main` (`0052f88`, `fd0193b`)**

> **Resolution (§0).** Fixed for observability. The middleware stack is now pure ASGI,
> so the middleware can time the whole invocation and log `bg_cpu_ms` separately
> (`api.py:296-305`). The header still reports response-phase CPU by design; the
> previously invisible background cost now appears in the logs.

`_diagnostics_cpu_header_middleware` (`api.py:171`) measures `time.process_time()` around `await call_next(request)`. Starlette's `Response.__call__` awaits `self.background()` **after** the response body has been sent, so background CPU lands outside that window while remaining inside the same ASGI invocation (and therefore inside the billed function duration).

Clean reproduction on this machine (9M-iteration background task):

```
HEADER  X-Cpu-Ms      = 0.92 ms      ← what the middleware reports
ACTUAL  process CPU   = 696.7 ms     ← whole request, includes the background task
UNBILLED / INVISIBLE  = ~695.8 ms of CPU
```

The same gap was observed against the real app: header **1.67 ms** vs **354.44 ms** true process CPU; and header **1.05 ms** vs **839 ms** wall time.

**Consequence.** The one instrument built to explain the CPU spike systematically under-reports the exact work causing it. Any remediation validated only against `X-Laterbox-Cpu-Ms` will look successful while the bill does not move.

**Fix.** Measure CPU across the full ASGI call including background work (wrap the app, or have the task record its own `process_time` delta into a shared counter exposed on the header/telemetry).

### F3 — Cold-start catalogue load streams every per-title document in all 8 shards — **Verified** · **FIXED on `main` (`61b48d0`, `88701dd`, `6f01513`)**

> **Resolution (§0).** Fixed. The cold path now reads a single pre-built
> `serving_pool` document instead of streaming every per-title document in all eight
> shards, with a one-time bootstrap fallback, and a shared quota circuit breaker now
> returns `429 Retry-After` instead of hammering Firestore.

`_load_catalog_shards` on a cache miss (`ei/v3_repository.py:1031`):

```python
sub_col = self._catalog_records_col(db, sid)
if hasattr(sub_col, "stream"):
    rec_snaps = list(sub_col.stream())     # ← every record doc in the shard
    extra_reads += len(rec_snaps)
```

and accounts it as `self._fs_reads += len(refs) + extra_reads` (`:1051`), `self._fs_full_scans += 1` (`:1052`). `CATALOG_SHARD_COUNT = 8` (`:47`); `CATALOG_CACHE_TTL_SEC` defaults to 3,600 s (`:50`).

Commit `6da5d6a` states this pattern cost **"1,600+ cold-start Firestore reads"** and fixed it for the *admin EI overview* path only. The **hot path** (`upsert_catalog_records` → `_load_catalog_shards` at `:1435`) still performs the full scan on any cache miss.

Vercel runs multiple short-lived isolates; each cold isolate pays a full scan on its first catalogue-touching request, and the 3,600 s TTL is per-process. 51K reads/week ÷ ~1,600 ≈ **~32 cold scans/week**, which matches the observed read volume without invoking any other cause. **Strong inference** that this is the dominant read contributor; the exact split is unconfirmed (§7).

**Fix.** Persist a manifest version and load only changed per-title docs (incremental), or move the catalogue index into a store with cheap prefix queries. A shared cache (KV/Redis) would also collapse per-isolate cold loads.

### F4 — Every catalogue response is `private` and therefore never CDN-cached — **Verified** · **OPEN**

All catalogue routes set `Cache-Control: private, …`:

```
api.py:3559  /search                 private, max-age=60,  stale-while-revalidate=120
api.py:3569  /search/suggest         private, max-age=30
api.py:3701  /detail/{id}            private, max-age=120, stale-while-revalidate=300
api.py:3838  /episodes/{id}          private, max-age=60,  stale-while-revalidate=120
api.py:3884  /episodes/{id}/metadata private, max-age=60,  stale-while-revalidate=120
api.py:3900  /staff/{id}/titles      private, max-age=120, stale-while-revalidate=300
api.py:4602  /movies                 private, max-age=120, stale-while-revalidate=300
api.py:4629  /tv-series              private, max-age=120, stale-while-revalidate=300
api.py:4730  /home                   private, max-age=120, stale-while-revalidate=300
```

Stream and signed-URL routes correctly use `no-store` (`api.py:3858`, `:3951`, `:3983`); config assets use `public, max-age=31536000, immutable` (`config/routes.py:399`).

`private` was introduced by `fa1046b` (2026-11-26). Before that commit `api.py` set **no** `Cache-Control`, so Vercel applied its default `public, max-age=0, must-revalidate` — also uncacheable. **The API has never been CDN-cacheable; `fa1046b` codified the status quo rather than causing it.** (Verified via `git blame`.)

Vercel's documented criteria for a cacheable response include "Response doesn't contain the `private`, `no-cache` or `no-store` directives in the `Cache-Control` header", and a request "doesn't contain an `Authorization` header". So today every catalogue request reaches the function.

### F5 — Catalogue bodies are user-independent, but response headers are not — **Verified** · **OPEN**

There is **no** reference in `api.py` to `request.state.auth_uid`, `is_anonymous`, `sign_in_provider`, `guest_uid`, or `auth_method` (grep: none). Catalogue payloads are built purely from query parameters and upstream data. The engine is a process-wide singleton with shared caches (`api.py:577-580`, `:2986-2993`), which independently proves the payload does not vary per user.

However `require_api_auth` sets **per-user response headers** (`security.py`):

```
security.py:735   X-Laterbox-User-Kind: account
security.py:864   X-Laterbox-User-Kind: guest
security.py:868   X-Laterbox-Auth-Path: appcheck
security.py:893   X-Laterbox-Auth-Path: firebase_account
security.py:933   X-Laterbox-Auth-Path: firebase_guest
security.py:949   Deprecation: true            (legacy API key)
security.py:950   X-Laterbox-Auth-Path: legacy_api_key
```

Enabling shared CDN caching without normalising those headers would serve one user's `X-Laterbox-Auth-Path`/`X-Laterbox-User-Kind` to another. That is a correctness and minor information-disclosure bug. **No `Set-Cookie` is set on app responses** (only read from upstream at `api.py:735-737`), and no `Vary` header is emitted.

### F6 — A CDN cache hit bypasses `require_api_auth` — **Strong inference** · **OPEN** (needs a product decision)

`require_api_auth` is a FastAPI dependency (`security.py:794`). On a Vercel CDN hit the function is never invoked, so the dependency never runs. For catalogue routes the body is public metadata, so this is not a data leak — but it **is** a change in security semantics: an unauthenticated caller would receive catalogue responses on a cache hit.

Whether it is acceptable is a product decision. It is the reason edge-side authentication (Cloudflare Worker) is meaningfully different from Vercel CDN caching for this API: the Worker can authenticate **before** looking up the cache, preserving the current contract. **Verified** that Vercel CDN hits skip function execution (definitional); **Strong inference** that no other layer re-checks auth (there is no Vercel middleware in this repo — `vercel.json` defines only `regions` and `functions`).

### F7 — Maintenance-mode middleware reads Firestore on every non-exempt request — **Verified** · **MITIGATED on `main` (`fd0193b`)**

> **Resolution (§0).** Mitigated, with a caveat. The middleware never blocks the
> event loop on Firestore — it calls `get_active_maintenance_if_configured()` via
> `asyncio.to_thread` (`api.py:268-278`), and that reads the process-local
> `_published_cache` through `get_published_policy_cached()` (`config/service.py:249`).
> The RAM fast path added by `fd0193b` was later removed as a redundant wrapper by
> `037a305`, so each request now pays a thread-pool hop; the Firestore read frequency
> is unchanged. The baseline claim below ("a read on every non-exempt request") was
> already an overstatement — see the note under the finding.

`enforce_maintenance_mode` (`api.py:202`) calls `config_service.get_active_maintenance_if_configured()` for every request not in the exempt sets (`api.py:180-198`). That reaches `get_published_policy_cached()` (`config/service.py:235`) → `config/repository.py:642` (`laterbox_config/published`).

The cache is **process-local** (`config/service.py:236-237` comment: "Vercel serverless workers do not share in-memory caches"), TTL default 60 s (`:238`) with a 120 s hard cap (`:241-244`) and a stale-while-revalidate refresh thread. So it is ~1 read per 60 s **per isolate**, not per request — modest, but multiplied by isolate churn. `enforce_minimum_app_version` (`security.py:352` → `config/service.py:475-489`) shares the same cache, so it adds no extra read.

**Note:** the docstring at `config/service.py:237` says "15s SWR / 30s hard cap" while the code uses 60 s / 120 s — a stale comment, not a bug.

### F8 — GZip compresses every response ≥ 2 KB, including multi-MB TTS audio — **Verified** · **FIXED on `main` (`0052f88`)**

> **Resolution (§0).** Fixed. `_SelectiveGZipMiddleware` (`api.py:154-172`) skips the
> `/api/assistant/tts` prefix, so multi-MB base64 audio is no longer GZipped.

`app.add_middleware(GZipMiddleware, minimum_size=2048, compresslevel=4)` (`api.py:154`). The TTS endpoint (`ai/tts.py:207`) returns base64 audio (`ai/tts.py:295-297`), and `_normalize_to_wav` (`ai/tts.py:139`) writes 16-bit PCM at 24 kHz mono by default — **48,000 bytes/second**. `AssistantTtsRequest.text` allows up to 4,000 characters (`ai/tts.py:64`), and the duration estimate (`ai/tts.py:133`) works out to ~320 s at that length, i.e. ~15.4 MB of WAV → **~20.5 MB of base64** before GZip.

zlib at level 4 over that payload is substantial CPU, and base64 of already-compressed audio is poorly compressible — so the compressor burns CPU for little size gain. Because GZip sits **inside** the CPU-header middleware (stack index 4 vs 2, §F10), that cost *is* measured — but it is also billed.

**Fix.** Raise `minimum_size`, skip `Content-Encoding` for audio content types, or lower `compresslevel` for large payloads.

### F9 — Per-process caches are effectively useless across Vercel isolates — **Verified** · **OPEN**

The engine singleton (`api.py:2986`, `_get_engine` at `:2990`) holds `_home_cache`, `_catalogue_cache`, `_detail_cache`, `_episodes_cache`, `_suggest_cache`, `_stream_cache`, etc. (`api.py:570-581`). The AI gateway response cache is likewise process-local, 512 entries (`gateway/service.py:84`, eviction at `:345`). Under Vercel's per-request/per-isolate model these caches warm only after repeated hits inside one isolate, so the effective hit rate is low and each cold isolate re-pays upstream work. **Strong inference** for magnitude; the mechanism is verified.

### F10 — Middleware order (verified by introspection) · **FIXED on `main` (`fd0193b`)**

> **Resolution (§0).** Fixed. The four stacked `BaseHTTPMiddleware` layers were
> replaced by a single pure-ASGI `_LaterboxRequestMiddleware`, and GZip was made
> selective. The stack on `main` @ `2fb61d9`, verified by printing
> `app.user_middleware` (Starlette prepends, so the last `add_middleware` call is the
> outermost), is:

```
0  _LaterboxRequestMiddleware  (outermost — pure ASGI; request-id, security headers,
                                route telemetry, CPU diagnostics,
                                non-blocking maintenance check)
1  _SelectiveGZipMiddleware    (skips /api/assistant/tts)
2  CORSMiddleware              (innermost)
```

> Because the pure-ASGI middleware is the outermost layer, its CPU window now encloses
> GZip, the maintenance check, and the background task — the three places the baseline
> stack leaked cost. The ordering hazards described below **no longer apply**. The
> original analysis is preserved below as the record of the defect **at baseline
> `6da5d6a`**.

At baseline, `app.user_middleware` in application order (index 0 = outermost) was:

```
0  add_security_headers                    (BaseHTTPMiddleware)
1  enforce_maintenance_mode                (BaseHTTPMiddleware)
2  _diagnostics_cpu_header_middleware      (BaseHTTPMiddleware)
3  _firestore_route_context_middleware     (BaseHTTPMiddleware)
4  GZipMiddleware
5  CORSMiddleware
```

Consequences:
- The maintenance-mode Firestore read (index 1) runs **outside** the CPU-header window (index 2) → its CPU is not reported.
- GZip (index 4) runs **inside** the CPU-header window → its CPU is reported.
- Background tasks run inside none of them → not reported (F2).

### F11 — Signed stream fetch probes up to 7 external domains sequentially — **Verified** · **OPEN**

`WEB_DOMAINS` (`api.py:275-283`) lists 7 hosts; the probe loop (`api.py:2126`) tries each in turn with a shared engine-level `Authorization: Bearer {token}` (`api.py:2148`), bounded by `_web_stream_budget()`. Any Cloudflare Worker proxying this path must respect Cloudflare's **6 simultaneous outbound connections per request** limit; sequential probing stays under it, but parallelising would not.

### F12 — AI egress bypasses the gateway's budget/breaker controls — **Verified** · **OPEN**

Direct Gemini HTTP calls exist outside the gateway: `ai/titles.py:87-127`, `ai/tts.py:223-287`, `ai/orchestrator.py:642-817`, `gateway/adapters.py:184-347`. `_check_gate_and_budget` (`gateway/service.py:184`) is invoked only at `:409`, `:593`, `:729` — i.e. only on the gateway paths. Title generation and TTS therefore incur model spend and CPU that the budget gate, circuit breakers, kill-switches, and usage accounting never see. This is a *cost* finding rather than a CPU-spike finding, but it compounds the overage.

### Non-findings (checked and excluded)

- **Traffic growth** is not the explanation: the CPU ramp (Nov 19 → peak Nov 30/Dec 1) aligns with the EI v3 backend landing (`77cdeba` Nov 28, `cd00e2d` Nov 29, 12-02 cluster), and the post-peak drop on Dec 4 aligns with the CPU remediation commit `15e0430`. **Verified** by `git log` correlation; **Strong inference** for causality.
- **A regression introduced by `private`** is excluded: the API was never cacheable before it (F4).
- **`Set-Cookie` poisoning of the CDN** is excluded: app responses set none (F5).
- **CORS misconfiguration as a CPU cause** is excluded (`api.py:133-154`; missing `X-Laterbox-Share-Key` is a separate audit finding).
- **`firestore.rules`** are not the cause: the catch-all is deny-all and config collections are explicitly named.

---

## 5. Cloudflare Workers assessment

### 5.1 What Cloudflare can and cannot do here

| Capability | Status for this API | Certainty |
|------------|--------------------|-----------|
| Worker **Custom Domain** on `api.laterbox.xyz` | **Blocked.** Requires an active Cloudflare zone; cannot attach to a hostname that already has a CNAME. `laterbox.xyz` NS = `dns1/dns2.registrar-servers.com` (Namecheap); `api.laterbox.xyz` → CNAME `445a7887f321562b.vercel-dns-017.com`. | Verified |
| **Cloudflare for SaaS** custom hostname via CNAME at Namecheap | **Viable.** Available on Free/Pro/Business; 100 hostnames included, $0.10/additional hostname/mo; the customer CNAMEs at *their own* authoritative DNS. Needs one Cloudflare zone at the provider. Free: no wildcard hostnames, no custom certs. | Verified (docs) |
| **Workers Caching** (`cache.enabled`) in front of an origin you don't control | **Viable.** The Worker's own `Cache-Control` on the response it returns governs cacheability, overriding the origin's `private`/`no-store`. Tiered cache + request collapsing by default. Requires Wrangler ≥ 4.69.0 (installed: 4.125.0). | Verified (docs + `wrangler --version`) |
| **Cache API** (`caches.default`) | Inferior: no tiered cache, no request collapsing; `cache.put` incompatible with tiered caching. | Verified (docs) |
| **KV** | Eventually consistent up to ~60 s → read-through only; unsuitable as a counter/dedupe store. Could hold the published-config snapshot to replace the per-isolate 60 s reads. | Verified (docs) |
| **Queues** | At-least-once + batching → a natural home for the passive-index job (F1/F3), moving it off the request path. | Verified (docs) |
| **R2** | Strongly consistent, no egress fee; not needed for this workload. | Verified (docs) |
| **6 outbound connections per request** | Bounds any Worker that mirrors the 7-domain probe (F11). | Verified (docs) |

### 5.2 Why Cloudflare does *not* fix the spike

A cache miss still runs the same origin code. At a 50 % hit rate the CPU bill halves; it does not address O(N·M). Worse, caching catalogue responses **suppresses the passive index**, because the index task only runs when the Origin handler runs — so aggressive caching and the current indexing design are in direct tension. That must be resolved (by moving indexing to a queue) before caching is turned on.

### 5.3 Cost

Workers Free: 100K req/day, 10 ms CPU/request → **not viable** (the origin already exceeds 10 ms CPU by two orders of magnitude, though Worker CPU excludes time waiting on `fetch`). Workers Paid: $5/mo, 10M req + 30M CPU-ms included, then $0.30/M req and $0.02/M CPU-ms. For a Worker that does edge auth plus cache lookup, paid tier is required. **Verified** (docs).

### 5.4 Decision

**Do not adopt Cloudflare Workers to solve the CPU spike.** Adopt it only if a concrete requirement emerges for **edge-side authentication with shared caching** — the one thing Vercel's CDN structurally cannot provide for this auth model (§F6). If that requirement does appear, the path is Cloudflare for SaaS (CNAME at Namecheap, no NS migration) plus Workers Caching on the inner entrypoint, with caching disabled on the gateway entrypoint.

An intermediate, vendor-neutral option deserves evaluation first: a **shared app-level cache** (KV/Redis/Upstash) for catalogue payloads and the published-config snapshot. It preserves in-app auth and fixes the per-isolate cold-start problem (F9) without adding an edge tier.

---

## 6. Ordered implementation plan

> **Status update (2026-12-07).** Phases 0–2 below are **done** — see §0. The
> remaining work is Phase 3 and F12, and the priority has changed: with the origin
> now cheap, the CDN work is a *cost* decision rather than a *survival* one. The
> original plan is preserved, with completion marked inline.

**Phase 0 — instrumentation (do first, so everything else is measurable)** — **DONE** (`fd0193b`)
1. ~~Make `X-Laterbox-Cpu-Ms` include background-task and maintenance-middleware CPU (F2, F10).~~ **Done** — pure-ASGI middleware now logs `bg_cpu_ms` separately (`api.py:296-305`).
2. Surface `get_passive_index_stats()` (`ei/v3_catalog.py:816`) and `_fs_full_scans` on the admin overview (already partly exposed via `firestore_telemetry`). — **Done**

**Phase 1 — remove the accidental cost (highest value, lowest risk)** — **DONE** (`0052f88`, `7cc4be9`)
3. ~~Remove redundant shard deep copies (`:1006`, `:1443`, `:1536`); copy only mutated records. Measured: this is ~95 % of the per-request CPU.~~ **Done** — copy-on-write per shard. Measured 3,107 ms → 144 ms.
4. ~~Move `_rebuild_catalog_indexes_locked()` out of the `for rec in records` loop (`ei/v3_repository.py:1532`) — rebuild once, after the loop, only if `dirty_shards`. Measured: 25 invocations → 2.~~ **Done** — incremental O(1) index maintenance; full rebuild only when records are actually removed (25 → 0 in the benchmark).
5. ~~Raise `GZipMiddleware` `minimum_size` / exempt audio (`api.py:154`).~~ **Done** — `_SelectiveGZipMiddleware` skips `/api/assistant/tts`.

**Phase 2 — take the index off the request path** — **DONE** (`7cc4be9`, `61b48d0`, `88701dd`)
6. ~~Move `index_upstream_payload_safely` to a queue/cron. Until then, `LATERBOX_DISABLE_PASSIVE_CATALOG_INDEX=1` is a safe kill-switch.~~ **Done in effect** — the passive index is **default OFF on Vercel** (`_is_passive_catalog_index_disabled`), with `LATERBOX_ENABLE_PASSIVE_CATALOG_INDEX` as the opt-in.
7. ~~Replace the per-isolate catalogue full scan with incremental manifest-based loading (F3).~~ **Done** — single-document `serving_pool` read path plus a shared quota circuit breaker returning `429 Retry-After`.

**Phase 3 — caching, deliberately** — **OPEN, re-evaluate before starting**
8. Normalise or strip per-user response headers from cacheable catalogue responses (F5).
9. Add `Vercel-CDN-Cache-Control: public, s-maxage=…, stale-while-revalidate=…` **while keeping** `Cache-Control: private, max-age=…` for browsers; verify with `x-vercel-cache: MISS → HIT`.
    *Open question (Strong inference): whether the `private` directive in `Cache-Control` still disqualifies Vercel caching when `Vercel-CDN-Cache-Control` is present. Must be settled empirically — see §7.*
10. Decide explicitly whether unauthenticated cache hits are acceptable (F6). If not, this is the trigger for Cloudflare Workers with edge auth (§5.4).

> **Re-evaluation note.** Items 8–10 were written when a catalogue request cost
> 0.5–3.1 s of origin CPU. It now costs ~144 ms, so a CDN hit saves proportionally
> less. Steps 8–10 should be re-scoped against current production numbers before
> implementation, not copied from this plan verbatim.

**Phase 4 — only if justified** — **NOT RECOMMENDED**
11. Cloudflare for SaaS + Workers Caching + Queues, or a shared app cache, whichever the Phase 3 decision requires. *The argument for this weakened after the origin remediation landed — see §0.*

**Additional remaining items (not in the original plan)**
12. **F12 — route direct Gemini egress (`ai/titles.py`, `ai/tts.py`) through the gateway** so the budget gate, circuit breakers, and usage accounting actually see it. This is the largest remaining unbounded cost.
13. **R1 + R2 + R2b — correctness gaps in the F1 fix** (see §0). Highest priority,
    because they are correctness regressions, not optimisation opportunities:
    - R1: `_providers_substantively_equal` ignores `detailPath` and `dubs`, so provider-only updates are silently discarded.
    - R2: the incremental index update does not produce the same lookup keys as the full rebuild (`pval.mediaKey` and colon-containing provider map keys are missing).
    - R2b: obsolete lookup keys are never removed.
    Regression gate: `python scripts/verify_catalog_index_regressions.py` (exits non-zero
    on failure). Interim mitigation: one rebuild per batch instead of one per record —
    O(N) per batch rather than O(N × M), which still captures most of the measured win
    because the deep copies were ~95 % of the cost.

---

## 7. What this analysis could not verify (and how the user can)

These are blocked by credentials this environment does not hold. They are the checks that would upgrade the marked inferences to Verified.

1. **Per-route CPU for `laterbox-moviebox-api`.** The installed Vercel CLI is authenticated to a *different* account with no `laterbox-*` project, and Observability Plus is not enabled (function metrics older than 30 min return `payment_required`). Run under the owning account:
   ```
   vercel metrics vercel.function_invocation.function_cpu_time_ms \
     --scope team_<ownerId> --group-by route --since 7d
   ```
2. **Whether `private` blocks `Vercel-CDN-Cache-Control` caching.** Send two requests and inspect the header:
   ```
   curl -sI https://api.laterbox.xyz/home -H 'x-firebase-appcheck: <valid>' | grep -i x-vercel-cache
   ```
   `MISS` twice = still uncacheable; `MISS` then `HIT` = cacheable.
3. **Firestore reads split by collection.** `gcloud` returns 403 on the Laterbox project (`gen-lang-client-0860665988`) for this account. Use the Firebase console → Firestore → Usage, per-collection, or grant `roles/monitoring.viewer`:
   ```
   gcloud monitoring time-series list \
     --project gen-lang-client-0860665988 \
     --filter 'metric.type="firestore.googleapis.com/document/read_count"'
   ```
4. **Live `x-vercel-cache` and `X-Laterbox-Cpu-Ms` on production** to confirm F2/F4 against real traffic.

---

## 8. Appendix — measurement methodology

- **Repository benchmark.** `scripts/bench_passive_index.py` (added with this document) instantiates the real `CatalogShardV3` / `CatalogRecordV3` / `EiV3Repository` classes from `ei/v3_repository.py` and invokes the **real** `upsert_catalog_records` with Firestore stubbed out (`_require_db` → `None`, so only the in-memory path runs). Populated N synthetic records across 8 shards; timed with `time.process_time()` (CPU, not wall).
  - To attribute cost per component, `_rebuild_catalog_indexes_locked` is monkey-patched at the class level to count invocations and accumulate its own CPU delta. This is what establishes the M + 1 invocation count and the O(N × M) scaling.
  - Record shape is varied deliberately (bare → + synopsis/cast → + provider maps → + 1536-dimension embedding) to expose how much the enrichment level drives the deep-copy cost; the range is reported rather than a single number.
  - Run it with: `python scripts/bench_passive_index.py --records 1600 --changed 24 --shape full`.
- **Background-task blind spot.** Minimal FastAPI app with the same `BaseHTTPMiddleware` + `time.process_time()` pattern and a CPU-bound `BackgroundTasks` callable, exercised through `TestClient`; compared header value to process-wide `process_time` delta and wall clock.
- **Middleware order.** Printed `api.app.user_middleware` after importing `api` in the venv.
- **Code citations.** Every `file:line` above was read directly at baseline `6da5d6a`, and each was re-checked mechanically: 78 assertions confirming the cited line contains the expected construct, plus a range check that every cited line exists in the cited file.
- **Docs.** Vercel CDN caching / `Vercel-CDN-Cache-Control` / `x-vercel-cache`; Cloudflare Workers Caching, Cache API, KV/Queues/R2 limits, Custom Domains, Cloudflare for SaaS, and Workers pricing — all read from current official documentation on 2026-12-06.

> **Caveat on the benchmark.** Synthetic records are not identical to production records, so the absolute millisecond figures are an estimate of the *order of magnitude*, not a prediction of the exact production bill. The *structural* findings — three deep copies, M + 1 rebuild invocations, O(N × M) scaling, and the CPU being invisible to the diagnostic header — are properties of the code and hold regardless of record content.

> **Caveat on the re-verification.** The before/after figures in §0 were produced by
> running the *same* benchmark script against two worktrees — baseline `6da5d6a` and
> `main` @ `2fb61d9` — in one environment, back to back, with the same N, M, and record
> shape. The comparison is therefore apples-to-apples on this machine. It is not a
> prediction of the production bill; it establishes that the defect was real, that the
> fix removed it, and by roughly how much.

> Note: this document deliberately contains no application-code changes. It is an analysis and a decision record; the fixes it describes belong in separate, individually validated commits. The §0 update is likewise documentation-only — it records what the maintainer already shipped and re-scopes the remaining plan; it changes no application code.
