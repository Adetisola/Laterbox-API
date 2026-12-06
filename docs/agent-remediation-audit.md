# Laterbox API — Agent Remediation Audit

**Status:** Ready for implementation
**Audit date:** 2026-12-05
**Repository:** `Adetisola/Laterbox-API` (private), branch `main`, HEAD `6da5d6a`
**Test baseline:** `277 passed, 2 warnings in 47.54s` (`python -m pytest -q`)
**Scope:** full-tree review of 109 tracked files (96 Python). All 85 FastAPI routes across 11 route modules were inventoried.

This document is the work order. Every finding has a stable ID, a severity, an exact `file:line` citation, the evidence that proves it, the impact, a concrete fix, and a verification command. An agent should implement findings **in ascending ID order within each severity band** so that each change is independently reviewable and testable.

**Conventions used throughout**

- `file:line` refers to the audit baseline (`6da5d6a`). Line numbers shift as fixes land; re-locate by symbol name when in doubt.
- **Critical** = data loss, credential leak, or auth bypass reachable in production.
- **High** = correctness or availability failure under normal traffic.
- **Medium** = correctness risk, drift risk, or hardening gap.
- **Low** = documentation, tooling, or hygiene.
- No secret values are reproduced in this document. Where a credential is referenced by name only, the fix must preserve that redaction.

---

## Severity summary

| Band | Count | IDs |
|---|---|---|
| Critical | 3 | C-01, C-02, C-03 |
| High | 9 | H-01 … H-09 |
| Medium | 17 | M-01 … M-17 |
| Low | 13 | L-01 … L-13 |
| **Total** | **42** | — |

---

## Critical

### C-01 — Admin endpoints authenticate with the public API key

**Location:** `security.py:137-139`

```python
def get_admin_token() -> Optional[str]:
    val = os.environ.get("MOVIEBOX_ADMIN_TOKEN", "").strip()
    return val or get_api_key()
```

`get_api_key()` reads `MOVIEBOX_API_KEY` — the key shipped to every mobile client and listed in `readme.md:40`. When `MOVIEBOX_ADMIN_TOKEN` is unset, the admin token *is* the public API key, so any client that knows the public key can call every admin-gated route.

**Impact:** Privilege escalation to admin. Admin-gated surfaces include `POST /updates/laterbox/cache/invalidate` (cache-invalidation abuse / forced upstream re-fetches), `GET /diagnostics/egress` (internal proxy and egress topology disclosure), and the `config` admin router (`config/routes.py`, 20 routes including publish, rollback, and audit reads).

**Proposed fix**

1. Delete the `or get_api_key()` fallback. Return `None` when `MOVIEBOX_ADMIN_TOKEN` is unset.
2. Fail **closed**: when the admin token is unset, admin-gated routes must return `503` with an explicit "admin token not configured" detail, never `401` (which implies a bad credential) and never fall through to another credential.
3. Keep the admin token distinct from the user/API key in the env template, and update `readme.md:43`, which currently documents the fallback as intended behavior ("falls back to `MOVIEBOX_API_KEY`").

**Verification**

```bash
# unset admin token -> 503, not 200/401
MOVIEBOX_API_KEY=public-key MOVIEBOX_ADMIN_TOKEN= bash -c 'python -m pytest -q tests/test_security.py -k admin'
```

Add a regression test asserting that with `MOVIEBOX_API_KEY` set and `MOVIEBOX_ADMIN_TOKEN` unset, `GET /diagnostics/egress` returns `503`, and that the same request with the public API key as `Authorization` does **not** return `200`.

---

### C-02 — Notification dedup marker is written before the rollup batch commits

**Location:** `notifications_intel/repository.py:474` (marker write) vs `:523` (batch creation) and `:569` (`batch.commit()`)

The dedup document is created eagerly per event:

```python
dedup_ref = dedup_col.document(ev.eventId)
try:
    dedup_ref.create({"createdAtMs": current_ms, "expireAt": expire_dt})
```

The daily rollup counters are written later in a separate Firestore batch. If `batch.commit()` raises, the dedup marker **already exists**, so the events are permanently invisible to the rollup. There is no `delete()` / rollback path — confirmed absent.

**Impact:** Silent, permanent under-counting of notification events. The failure mode is invisible: `accepted` was already incremented, the request returns `200`, and no error is recorded. This is the exact failure class that makes analytics untrustworthy.

**Proposed fix**

Make marker creation and rollup increment a single atomic Firestore batch, and only create the dedup marker as part of that batch:

1. Accumulate all accepted events in memory; do not write dedup markers during the scan.
2. Build one `db.batch()` containing, for each accepted event: `dedup_col.document(eventId).create(...)` (not `.set()`, so a concurrent writer's marker still causes `AlreadyExists`) plus the daily-rollup `set(..., merge=True)` operations.
3. Commit once. On `AlreadyExists` for any marker, fall back to per-event processing for that event only, and re-evaluate the rollup delta for it.
4. Do not increment `accepted` until the batch commits.

Alternative if per-event `create()` semantics inside a batch are unavailable in the pinned `firebase-admin` version: use a transaction per event that creates the marker and increments the rollup counters together.

**Verification**

```bash
python -m pytest -q tests/ -k "notification"
```

Add a regression test that forces `batch.commit()` to raise and asserts: (a) the request returns a non-2xx, (b) no dedup marker survives, and (c) re-ingesting the same event afterwards is accepted and counted.

---

### C-03 — Admin session cookie is returned in the JSON response body

**Location:** `config/routes.py:175-184`

```python
return {
    "status": "ok",
    "admin": {...},
    "sessionCookie": session_cookie,
    "expiresInSeconds": body.expiresHours * 3600,
}
```

The bearer-style session credential is serialized into the response body rather than being set as an `HttpOnly` cookie.

**Impact:** The credential lands in any access log, APM trace, error report, or `curl` transcript that records response bodies. It also bypasses the `HttpOnly` / `Secure` / `SameSite` protections that a cookie response would get for free. If the admin client stores the JSON body, the cookie has been exfiltrated through normal telemetry.

**Proposed fix**

1. Set the session as a cookie via `Response.set_cookie(...)` with `httponly=True`, `secure=True` (configurable for local dev), `samesite="strict"`, and `path="/config"`.
2. Remove `sessionCookie` from the JSON body entirely. Return only non-sensitive metadata.
3. Ensure the admin client reads the cookie via `Set-Cookie` and sends it with `credentials: "include"`.
4. If a non-browser admin client exists that cannot hold cookies, use a short-lived token exchanged over the cookie session instead of returning the long-lived session secret directly.

**Verification**

```bash
python -m pytest -q tests/ -k "admin_session or config_auth"

# admin provisioning script parses cleanly (no Firebase call)
python scripts/provision_admin.py --help
```

Add a regression test asserting `sessionCookie` is absent from the response JSON and that `Set-Cookie` carries `HttpOnly` and `SameSite`.

---

## High

### H-01 — AI title generation, TTS, and assistant chat bypass the model gateway

**Locations:** `ai/titles.py:30,90,106`; `ai/tts.py:34,245,249`; `ai/orchestrator.py:42,642`

`ai/titles.py` and `ai/tts.py` call the Gemini REST API directly:

```python
GEMINI_GENERATE_BASE = "https://generativelanguage.googleapis.com/v1beta/models"   # titles.py:30, tts.py:34
url = f"{GEMINI_GENERATE_BASE}/{model}:generateContent"                            # titles.py:90, tts.py:249
```

They never import `gateway`. The gateway already defines routes for exactly these tasks — `gateway/models.py:223` (`title_generation`) and `gateway/models.py:230` (`assistant_tts`) — but no caller uses them.

`ai/orchestrator.py` is partially integrated and partially bypassing:

| Control | Titles | TTS | Orchestrator |
|---|---|---|---|
| `globalPaused` | no | no | yes (`orchestrator.py:596`) |
| `disabledModels` | no | no | yes (`orchestrator.py:608`) |
| Circuit breaker | no | no | yes (`orchestrator.py:613`) |
| Budget gate (`_check_gate_and_budget`, `gateway/service.py:184`) | no | no | **no** — called only at `gateway/service.py:409,593,729`, never from orchestrator |
| Response cache | no | no | **no** |
| Usage recorded | no | no | partially — `record_external_call` at `orchestrator.py:758,788,810` |

**Impact:** Three concrete failures. (1) Budgets and quotas are unenforceable for the highest-volume AI surface — a client can drive unbounded Gemini spend through `/api/assistant/tts`. (2) `globalPaused` and `disabledModels` can be bypassed entirely via the two unauthenticated-by-gateway modules. (3) The orchestrator's `record_external_call` calls report usage *after* the call, so they cannot gate the call that follows.

**Proposed fix**

1. Route `ai/titles.py` and `ai/tts.py` through the gateway using the already-defined `title_generation` and `assistant_tts` task routes. Use `gateway/service.py`'s public generate path so the budget gate, breaker, cache, and usage accounting all apply.
2. In `ai/orchestrator.py`, replace the direct adapter call with the gateway's gated generate path; keep the existing `globalPaused` / `disabledModels` / circuit checks as defense in depth, not as the primary gate.
3. Add `title_generation` and `assistant_tts` to the gateway metrics enumeration at `gateway/service.py:906` so their spend appears in `/diagnostics/egress` (see M-08).
4. Remove the now-dead direct `httpx` client construction from both modules.

**Verification**

```bash
python -m pytest -q tests/ -k "tts or ai_foundation or ai_orchestrator"
```

Add tests asserting: setting `globalPaused=true` makes `/api/assistant/tts` return the gateway's paused response; and an exhausted daily token budget makes the same route return `429` **without** issuing an upstream request (assert the upstream mock was never called).

---

### H-02 — Dashboard renders untrusted upstream strings into `innerHTML`

**Location:** `api.py:3408` (suggestion list), `api.py:3464-3478` (stream list), plus `api.py:3482,3487`

```python
dropdownList.innerHTML = list.map(item => `... ${item.text} ...`)   # 3408
streamList.innerHTML = streams.map((s, idx) => `... ${s.quality} ... ${s.format} ... ${s.url} ... ${s.codec}`)  # 3464-3478
```

`item.text`, `s.quality`, `s.format`, `s.url`, `s.codec`, and the error message at `api.py:3487` originate from upstream MovieBox responses and are interpolated into HTML without escaping. `s.url` is also placed into an `onclick`/`href` context, where a `javascript:` or quote-bearing value breaks out of the attribute.

**Impact:** Stored XSS in the dashboard origin. Because the dashboard is served from the API origin and the API accepts `X-API-Key` via header, a crafted upstream value can execute script with access to the page and any token the page holds.

**Proposed fix**

1. Build DOM nodes with `document.createElement` and assign text via `textContent`; never interpolate into `innerHTML`.
2. For the URL, parse it with `new URL(value, location.origin)` and reject any scheme that is not `http:` or `https:` before assigning it to `href` or `src`.
3. Set `rel="noopener noreferrer"` on any link that opens a new tab.
4. Render the error text at `api.py:3487` via `textContent` too.

**Verification**

Add a test that stubs the upstream search/stream payloads with values containing `<img src=x onerror=alert(1)>`, `javascript:alert(1)`, and `"` characters, requests the dashboard, and asserts the response contains no unescaped `<script>`-capable markup from the payload. Prefer a DOM-level assertion (parse the served HTML and check the payload appears only as text) over a raw substring check.

---

### H-03 — Dashboard `fetch()` calls send no authentication header

**Location:** `api.py:3401`, `api.py:3442-3444`

```javascript
const res = await fetch(`/search/suggest?q=${encodeURIComponent(val)}`);
fetch(`/api/stream/${subjectId}?se=${se}&ep=${ep}`).then(r => r.json()),
fetch(`/api/stream/${subjectId}/captions?se=${se}&ep=${ep}`).then(r => r.json()),
fetch(`/detail/${subjectId}`).then(r => r.json()).catch(() => null)
```

Every dashboard route is API-key gated (`/search/suggest`, `/api/stream/*`, `/detail/*` all carry `Depends(security.require_api_auth)`), but the dashboard's own `fetch()` calls attach no `Authorization` or `X-API-Key` header.

**Impact:** The dashboard is broken in every deployment that has auth enabled — suggestions and stream resolution silently fail while the page itself renders (the page route is separately gated, so a user who loaded it with a key in the URL bar gets an empty dashboard). The two findings compound: a user who pastes the key into the dashboard URL sees nothing happen, and may conclude the API is broken rather than that the dashboard cannot authenticate.

**Proposed fix**

1. Capture the API key once when the dashboard page is served (it is already known at that point, since the page route is gated) and inject it into the script as a value — **not** by string-concatenating it into the HTML unescaped. Prefer embedding it in a `<script type="application/json">` block and reading it with `JSON.parse`, so it is escaped by construction.
2. Send it as `Authorization: Bearer <key>` (or `X-API-Key`) on every dashboard `fetch()`.
3. Never log or persist the key in browser storage.
4. Handle `401`/`403` responses explicitly in the dashboard with a visible "session expired / key required" message rather than swallowing the error.

**Verification**

Add a test that requests the dashboard with a valid API key and asserts the served HTML contains a mechanism to attach the credential to subsequent requests, and a browser-level test (or `TestClient` + a small JS assertion) confirming the suggestion request includes the header.

---

### H-04 — `detail_path` is interpolated into the upstream URL without encoding

**Location:** `api.py:2135` (query interpolation), `api.py:2138` (Referer path segment), `api.py:2285,2288` (download-URL variant), `api.py:3911` and `api.py:3848` (query parameters)

```python
play_url = (
    f"{domain}/wefeed-h5api-bff/subject/play?"
    f"subjectId={subject_id}&se={season}&ep={episode}&detailPath={detail_path}&"
    ...
)
referer = f"{domain}/movies/{detail_path}?id={subject_id}&type=/movie/detail&detailSe=&detailEp=&lang=en"
```

`detail_path` arrives from the caller as `Query(None, max_length=256)` — length-checked but otherwise unvalidated — and is concatenated into both a query string and a path segment.

**Impact:** Query-parameter injection. A `detail_path` of `x&subjectId=999` overrides the real `subject_id`; a `#` or `?` truncates or rewrites the remainder of the upstream URL. Length is capped at 256 characters, which bounds but does not eliminate the impact — an injected parameter can still select a different subject. The `Referer` header path segment can additionally be broken with `/../`.

**Proposed fix**

1. Validate `detail_path` against an allow-list regex for a MovieBox detail slug (e.g. `^[A-Za-z0-9._~-]+/[A-Za-z0-9._~-]+$`, or whatever the upstream slug grammar actually is — confirm against upstream traffic before locking the pattern).
2. Independently, URL-encode when interpolating: use `urllib.parse.urlencode({...})` for the query and `urllib.parse.quote(detail_path, safe="")` for the path segment. Defense in depth — do both.
3. Apply the same validation at `/episodes/{subject_id}/sizes` (`api.py:3848`).

**Verification**

```bash
python -m pytest -q tests/ -k "stream"
```

Add tests asserting that `detail_path="x&subjectId=999"` produces an upstream URL whose parsed query has exactly one `subjectId` key with the caller's value, and that a `detail_path` containing `?`, `#`, or `/../` is rejected with `400`.

---

### H-05 — GET routes perform Firestore writes

**Locations:** `api.py:3554`, `:3677`, `:3908`, `:4593`, `:4620`, `:4722`

Six `GET` handlers accept a `BackgroundTasks` parameter and enqueue writes:

```python
@app.get("/home", ..., background_tasks: BackgroundTasks, ...)   # 4722
```

`/home` writes to the EI v3 catalog index (`background_tasks.add_task(ei_v3_catalog.index_upstream_payload_safely, filtered)` at `api.py:4744`); `/search`, `/detail/{id}`, `/movies`, and `/tv-series` index upstream payloads (`api.py:3561,3703,4613,4640`); `/api/stream/{id}` writes stream-outcome observations (`api.py:3936,3943`).

**Impact:** GET is defined to be safe and idempotent. A crawler, a link prefetcher, a browser preload scanner, or a CDN revalidation can trigger writes and Firestore costs without any user intent. Combined with the dashboard's unauthenticated `fetch()` calls (H-03), a page load can drive write volume. It also makes the responses non-idempotent and pollutes analytics with non-human traffic.

**Proposed fix**

1. Move every state-mutating side effect off GET. Prefer explicit `POST` endpoints for indexing and analytics, or move the work to a background worker / queue triggered by the server side of a POST.
2. If a GET-triggered write must be retained for now, gate it behind an explicit opt-in query parameter (`?index=1`, mirroring the existing `?refresh=1` convention at `updates.py`) and default it off.
3. Ensure analytics ingestion never happens from a GET path.

**Verification**

Add a test that asserts no Firestore write occurs for a bare `GET /home` — e.g. by wrapping the repository's write method with a spy and asserting zero calls.

---

### H-06 — `id()`-keyed cache can serve stale content after object reuse

**Location:** `api.py:4717-4744`

```python
_HOME_FILTERED_CACHE: Dict[Tuple[int, Optional[str]], Dict[str, Any]] = {}
...
raw_id = id(raw_home)
cache_key = (raw_id, normalized_kind)
```

`id()` is the memory address of the payload object. CPython reuses addresses after garbage collection, so a new payload can collide with a freed one's address and receive the *old* filtered content. The cache also evicts by clearing the whole dict (`api.py:4736-4737`), so it is a cliff rather than an LRU.

**Impact:** Users can receive stale or entirely wrong home-feed content. The failure is intermittent and timing-dependent, which makes it close to undebuggable in the field.

**Proposed fix**

1. Do not key on `id()`. Key on a content-derived identity: a hash of the upstream payload, or the upstream cache's own cache key/version.
2. Replace the clear-on-overflow eviction with a proper bounded LRU (`OrderedDict` with `move_to_end` and `popitem(last=False)`), matching the pattern already used in `ai/tts.py:301-304`.
3. Apply the same review to every other `id()`-keyed or unbounded dict in `api.py`.

**Verification**

```bash
python -m pytest -q tests/ -k "home"
```

Add a test that constructs two distinct payloads, forces the first to be garbage collected, and asserts the cache does not return the first payload's filtered result for the second.

---

### H-07 — `_SingleFlightGroup` re-raises a `BaseException` captured in another thread

**Location:** `api.py:517`, `api.py:529-535`

```python
if entry["error"] is not None:
    raise entry["error"]     # 517
...
except BaseException as exc:
    with self._lock:
        entry["error"] = exc   # 529-535
```

A `BaseException` raised in the leader thread — `KeyboardInterrupt`, `SystemExit`, `asyncio.CancelledError` — is stored and re-raised in a *different* thread's stack. `KeyboardInterrupt` and `SystemExit` in a worker thread terminate that thread rather than the process, and `CancelledError` escaping into a sync worker corrupts the caller's cancellation semantics. The traceback is also spliced across two threads.

**Impact:** Intermittent worker-thread death and hard-to-diagnose cancellation bugs, with no direct path to the originating exception.

**Proposed fix**

1. Catch `Exception` instead of `BaseException` in the leader path. Let `BaseException` propagate without being published to waiters — but then waiters block forever on `entry["done"]`. So: publish a **separate** `fatal` marker for `BaseException` and have waiters raise a fresh `RuntimeError("upstream worker aborted")` rather than re-raising the original object.
2. Ensure the `finally` path always sets `done=True` and calls `notify_all()`, so waiters can never hang.

**Verification**

Add a test where the leader function raises `KeyboardInterrupt`; assert the waiter receives a `RuntimeError` (not `KeyboardInterrupt`) and that the group does not deadlock.

---

### H-08 — TTS cache has no TTL, so stale audio is served indefinitely

**Location:** `ai/tts.py:35` (`TTS_CACHE_MAX_ENTRIES`), `ai/tts.py:58` (`_tts_cache`), `ai/tts.py:301-304` (insert)

```python
_tts_cache[key] = dict(result)
_tts_cache.move_to_end(key)
while len(_tts_cache) > TTS_CACHE_MAX_ENTRIES:
    _tts_cache.popitem(last=False)
```

The cache is a bounded LRU with **no expiry**. Entries live until evicted by the 50-entry ceiling. Because eviction is FIFO-by-insertion and the cache is shared process-wide, a popular item can persist for the process lifetime.

**Impact:** Once the Gemini voice or model changes, the old audio remains served for as long as the process runs. On a long-lived serverless container this can be hours. There is also no way to invalidate the cache without a restart — no TTL, no version, and no admin endpoint.

**Proposed fix**

1. Add a TTL to each cache entry (store `(expires_at, payload)`); make it configurable via an env var, e.g. `LATERBOX_TTS_CACHE_TTL_SEC`, defaulting to something conservative such as 3600.
2. Include the resolved model and voice in the cache key (verify the key already includes both — if not, add them, since a voice change must not return the previous voice's audio).
3. Add a cache-clear path alongside the existing release-cache invalidation endpoint (`updates.py`).
4. Apply the same TTL treatment to any other module-level cache you touch during H-01's refactor.

**Verification**

```bash
python -m pytest -q tests/test_tts.py
```

Add a test that sets a short TTL, waits it out, and asserts a second request re-fetches from upstream.

---

### H-09 — `globalPaused` and `disabledModels` are checked, but the orchestrator's own gate is bypassed

**Location:** `ai/orchestrator.py:596,608,613` vs `gateway/service.py:184,409,593,729`

The orchestrator performs its own policy checks but never calls `_check_gate_and_budget` (`gateway/service.py:184`). It reads `gw._is_circuit_open(m)` at `orchestrator.py:613` — a **private** method — rather than going through the gateway's public generate path.

**Impact:** Budget enforcement, per-task routing, response caching, and the canonical circuit-breaker logic are all skipped for assistant chat, the product's most expensive AI surface. The private-method dependency also means any refactor of the gateway's internals silently changes orchestrator behavior.

**Proposed fix**

Fold this into H-01's fix: route orchestrator generation through the gateway's public generate API so the canonical gate applies. Then remove the duplicated checks at `orchestrator.py:596-613` (or keep them as an explicit pre-flight assertion against the same policy object the gateway will consult, so the two can never disagree).

**Verification**

Assert in a test that an exhausted budget produces a `429` from `/ai/...` **and** that no upstream call was made.

---

## Medium

### M-01 — Notification collections ignore `LATERBOX_FIRESTORE_COLLECTION_PREFIX`

**Location:** `notifications_intel/repository.py:454-455`, `notifications_intel/repository.py:591`

```python
dedup_col = db.collection("notification_events_dedup")
daily_col = db.collection("notification_daily")
```

Hardcoded. Every other Firestore-backed module honors the prefix — `analytics/repository.py:1055-1059` uses `f"{self._prefix}_analytics_events"` etc., and `config/repository.py:605-611` uses `f"{self._prefix}_config"`, `f"{self._prefix}_config_revisions"`, `f"{self._prefix}_config_audit"`.

**Impact:** Multi-tenant / multi-environment deployments write notification data into one shared, un-prefixed collection. Staging writes pollute production counters, and two environments overwrite each other's rollups. Also breaks any plan to run more than one logical deployment against one Firebase project.

**Proposed fix**

Introduce the same `_prefix` resolution pattern used by `analytics/repository.py` and `config/repository.py`, and build the two collection names from it. Check `notifications_intel/repository.py` for every other hardcoded collection name — there are at least the two above, plus the per-hour subcollection paths, which must use the same prefix.

**Verification**

Add a test that constructs the repository with a non-default prefix and asserts every collection name it touches starts with that prefix.

---

### M-02 — Notification dedup cache clears wholesale at capacity

**Location:** `notifications_intel/repository.py:484-486` (`if len(self._seen_cache) > 10_000: self._seen_cache.clear()`)

```python
if len(self._seen_cache) >= <cap>:
    self._seen_cache.clear()
```

The in-memory seen-set is cleared entirely when it hits its cap, rather than evicting the oldest entries. `analytics/repository.py:289-297` and `analytics/repository.py:918-926` do this correctly with a bounded deque plus a companion set.

**Impact.** After a burst of traffic, the entire dedup memory is dropped, so previously-seen events can be replayed against Firestore until the persistent dedup marker catches them. It creates a thundering-herd of writes right after the burst.

**Proposed fix**

Port the `analytics/repository.py` eviction pattern: a bounded `deque` for FIFO order plus a `set` for O(1) membership, evicting the oldest entries one at a time.

**Verification**

Assert that after exceeding the cap, the oldest entries are evicted while the newest remain, and that previously-seen recent IDs are still recognized as duplicates.

---

### M-03 — Documentation describes a Firestore layout the code does not use

**Locations:** `docs/remote-control-plane.md:6`; `docs/ei-v3-architecture.md:33`; code at `config/repository.py:400,605-611` and `ei/v3_repository.py:47`

`docs/remote-control-plane.md:6` claims:

> Firestore Collections (prefixed by `LATERBOX_FIRESTORE_COLLECTION_PREFIX`, default `laterbox_remote_config`):
> - `<prefix>/published` …
> - `<prefix>/draft` …
> - `<prefix>_revisions/<revision>` …
> - `<prefix>_audit/<eventId>` …

The code actually uses:

| Documented | Actual | Source |
|---|---|---|
| default prefix `laterbox_remote_config` | `laterbox` | `config/repository.py:400` |
| `<prefix>/published` | `{prefix}_config` doc `published` | `config/repository.py:605` |
| `<prefix>/draft` | `{prefix}_config` doc `draft` | `config/repository.py:605` |
| `<prefix>_revisions/<rev>` | `{prefix}_config_revisions` doc `{rev}` | `config/repository.py:608` |
| `<prefix>_audit/<eventId>` | `{prefix}_config_audit` doc `{eventId}` | `config/repository.py:611` |
| — | `{prefix}_ei_v3_catalog/shard_XX` | `ei/v3_repository.py:47` |

`docs/ei-v3-architecture.md:33` names the shard collection `laterbox_ei_catalog_shards`; the code uses `{prefix}_ei_v3_catalog` with 8 shards (`CATALOG_SHARD_COUNT = 8`).

**Impact:** Anyone provisioning Firestore indexes, writing rules, or a migration from these docs creates the wrong collections. The docs were written in commit `009f601` and never updated as the code changed. This is the single highest-value documentation fix, because it is wrong in a way that causes operational mistakes rather than merely being incomplete.

**Proposed fix**

Rewrite the Firestore layout section of `docs/remote-control-plane.md` as a table of `collection / document / code reference`, with the prefix default stated as `laterbox` and the real separator shown (`_config`, `_config_revisions`, `_config_audit`). Correct `docs/ei-v3-architecture.md:33` to `{prefix}_ei_v3_catalog` with 8 shards. Derive the names from the code rather than restating them, and add a test that asserts every collection name referenced in the docs matches the code (see L-03).

---

### M-04 — `firestore.rules` hardcodes the default prefix

**Location:** `firestore.rules:9-20`

```rules
match /laterbox_config/{docId} { allow read, write: if false; }
match /laterbox_config_revisions/{revId} { allow read, write: if false; }
match /laterbox_config_audit/{eventId} { allow read, write: if false; }
match /{document=**} { allow read, write: if false; }
```

**Impact:** Low. The catch-all `match /{document=**}` denies everything, so the rules are safe regardless of prefix — the explicit blocks are redundant rather than dangerous. But they encode the default prefix in a second place, so a prefix change leaves misleading dead rules behind, and a reader may believe the specific blocks are load-bearing.

**Proposed fix**

Either delete the three redundant explicit blocks (the catch-all already denies all client access, and the file's own comment says the Admin SDK bypasses rules), or keep them and add a comment stating they mirror the default prefix and that the catch-all is the actual control. Add the analytics, notifications, and EI v3 collections if the explicit style is kept, so the rules list every collection the backend writes.

---

### M-05 — `CRON_SECRET` gates the EI v3 cron route but is absent from `.env.example`

**Location:** `ei/v3_routes.py:239`; missing from `.env.example`

```python
cron_secret = os.environ.get("CRON_SECRET", "").strip()
```

The route is the trigger for the entire EI v3 refresh pipeline (`docs/ei-v3-architecture.md:33`). The secret is present in the test suite (`tests/test_ei_v3_pipeline.py:364`, `tests/test_ei_v3_storage_concurrency_security.py:298`) but missing from the operator-facing template.

**Impact:** An operator following `.env.example` never sets `CRON_SECRET`, so the cron route either always rejects or — depending on the empty-secret comparison — accepts an empty secret. Confirm the behavior at `ei/v3_routes.py:239-250`: if an unset secret means "no secret required", the route is unauthenticated.

**Proposed fix**

1. Add `CRON_SECRET` to `.env.example` with a generation hint (`openssl rand -hex 32`).
2. Verify and make explicit that an unset `CRON_SECRET` **fails closed** (503), consistent with the treatment of `LATERBOX_SHARE_METADATA_KEY` at `security.py:974-977`.
3. Confirm the constant-time comparison used for the cron secret.

**Verification**

Add a test asserting the cron route returns `503` when `CRON_SECRET` is unset, and `401` when a wrong secret is presented.

---

### M-06 — `LATERBOX_SHARE_METADATA_KEY` is missing from `.env.example`

**Location:** `security.py:142-144` (`get_website_metadata_key`), `security.py:972-984` (the 503 fail-closed path and header consumption); missing from `.env.example`

The server-to-server share-metadata auth path reads this key. It is absent from the template, and the CORS allow-list does not include the header it uses (`X-Laterbox-Share-Key`) — see H-02's companion fix in M-07.

**Impact:** The website's share-metadata fetch fails with `503` until the operator discovers the variable name from the source.

**Proposed fix**

Add `LATERBOX_SHARE_METADATA_KEY` to `.env.example` with the note that it authenticates the Laterbox Website's server-to-server metadata fetch.

---

### M-07 — CORS `allow_headers` omits `X-Laterbox-Share-Key`; `allow_methods` omits PATCH

**Location:** `api.py:136-152`

```python
allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
allow_headers=["Authorization", "Content-Type", "X-API-Key", ...],
```

`X-Laterbox-Share-Key` is consumed at `security.py:980-983` but is not in `allow_headers`. `PATCH` is absent from `allow_methods`.

**Impact:** The `PATCH` omission is cosmetic — no `PATCH` routes exist (confirmed: the route inventory contains no `PATCH`). The header omission is real for any browser-based caller that needs to send the share key cross-origin: the preflight fails.

**Proposed fix**

Add `"X-Laterbox-Share-Key"` to `allow_headers`. Leave `allow_methods` as-is unless a `PATCH` route is added; if you prefer symmetry, add `"PATCH"` and note it is unused.

---

### M-08 — `TaskKind`, `DEFAULT_TASK_ROUTES`, and the metrics enumeration are three separate lists

**Locations:** `gateway/models.py:60-72` (`TaskKind` literal), `gateway/models.py:166-244` (`DEFAULT_TASK_ROUTES`), `gateway/service.py:906` (metrics enumeration)

`TaskKind` lists 11 kinds. `DEFAULT_TASK_ROUTES` defines routes for those kinds. The metrics block iterates `DEFAULT_TASK_ROUTES.keys()`, so it is derived — that part is fine. The risk is `TaskKind` itself: it is a hand-maintained `Literal` that must stay in sync with the route table, and nothing enforces that.

**Impact:** Adding a route without adding the `Literal` arm produces a type error only where the literal is used to constrain; removing one produces a mismatch that surfaces as a confusing runtime `KeyError` far from the edit.

**Proposed fix**

Derive `TaskKind` from the route table instead of hand-maintaining it — e.g. build the Literal via `typing.Literal[*DEFAULT_TASK_ROUTES.keys()]` (Python 3.11+), or make `TaskKind = str` with a runtime validation. Confirm the project's minimum Python version before choosing the `Literal[*tuple]` form (it requires 3.11).

---

### M-09 — Metadata-version hashing is duplicated across three call sites with a 21-argument list

**Locations:** `ei/v3_catalog.py:297-344` (implementation), `ei/v3_catalog.py:632`, `ei/v3_ingestion.py:559`, `ei/v3_ingestion.py:837` (call sites); separate v2 implementation at `ei/models.py:214-228`

There is one v3 implementation, `_compute_metadata_version`, but three call sites each pass the same ~21 arguments positionally. A separate, older implementation exists for v2 at `ei/models.py:214`.

**Impact:** Positional argument lists of this length are highly error-prone. A new field added to the implementation must be threaded through all three call sites by hand; missing one produces a *different* hash for the same content, invalidating cache keys and causing silent cache misses (or, worse, false cache hits across versions). The v2/v3 split means the same logical content can hash differently depending on which pipeline wrote it.

**Proposed fix**

1. Change `_compute_metadata_version` to take a single model/dataclass rather than 21 positional parameters, so new fields are added in one place.
2. At each call site, pass the model instance. This eliminates the duplicated argument lists.
3. Decide whether v2 and v3 must produce identical hashes for identical content. If yes, have `ei/models.py:214` delegate to the v3 implementation; if no, document the deliberate difference and include the schema version in the hash input so the two can never collide.
4. Add a test that asserts all three call sites produce the same hash for an identical input object.

---

### M-10 — Composer strategy allow-list, prompt, and runtime handling disagree

**Location:** `ei/v3_composer.py:44-55` (`_ALLOWED_STRATEGIES`, 10 entries), `ei/v3_composer.py:512-516` (prompt list, 9 entries), `ei/v3_composer.py:594` (allow-list fallback), `ei/v3_composer.py:595-598` (runtime check)

- `_ALLOWED_STRATEGIES` contains `new_episodes`; the prompt's strategy list does **not**.
- The runtime check at `:595-598` special-cases `"because_you_watched"` (`:597`), which is **not** in `_ALLOWED_STRATEGIES` and **not** in the prompt.

**Impact:** The model is never told it may use `new_episodes`, so that strategy is unreachable. Meanwhile, if the model emits `because_you_watched` (a plausible construction, since the prompt's phrasing invites "because you watched …"), it falls through the allow-list at `:594` and is silently rewritten to `picked_for_you`, while `:597` still treats it as a "because you watched" rail. The result is a rail whose strategy label and its anchor-resolution logic disagree.

**Proposed fix**

1. Make the prompt list, `_ALLOWED_STRATEGIES`, and the runtime special-cases one source of truth. Define the set once and interpolate it into the prompt string so the two cannot drift.
2. Decide the intended canonical name for the "because you watched" behavior. If `because_you_enjoyed` is canonical, map `because_you_watched` → `because_you_enjoyed` explicitly *before* the allow-list check, and drop the ad-hoc special case at `:597`.
3. Add `new_episodes` to the prompt or remove it from the allow-list — whichever is intended.

**Verification**

Add a test that parses the prompt template, extracts the strategy list, and asserts it equals `_ALLOWED_STRATEGIES` exactly.

---

### M-11 — `catalogProviders.requestsPerMinute` is declared but never enforced

**Location:** `gateway/models.py:139` (`"requestsPerMinute": 45`), `ei/v3_ingestion.py:343,690,778` (hardcoded pacing)

The policy declares 45 requests/minute for the `moviebox` provider. The ingestion path instead calls `circuit.pace_async(0.12)` (`ei/v3_ingestion.py:343`) and `circuit.pace_async(0.18)` (`:690`, `:778`) — 0.18 s between requests is ≈333 requests/minute, roughly 7× the declared limit.

**Impact:** The upstream provider sees far more traffic than the policy states. If the upstream throttles or bans the client IP, the policy that was supposed to prevent that is inert. `maxConcurrency: 3` (`gateway/models.py:140`) is likewise never read from the policy.

**Proposed fix**

Read `requestsPerMinute` from the effective provider policy and derive the pacing interval as `60 / rpm` instead of hardcoding it. Apply the same to `maxConcurrency` — derive the semaphore bound from the policy. Keep the hardcoded values only as an explicit fallback default.

**Verification**

Add a test that sets `requestsPerMinute` to a small value (e.g. 60) and asserts the observed inter-request interval is ≥1 s, using a fake clock rather than real sleeps.

---

### M-12 — Private gateway internals are used from outside the gateway

**Locations:** `ei/v3_catalog.py:903`, `ei/v3_catalog.py:1120`, `ei/v3_ingestion.py:420`

```python
adapter = gateway._adapters.get("google_gemini")
```

Three modules reach into the gateway's private `_adapters` dict to obtain a raw provider adapter. `scripts/perf_harness.py:191-195` goes further and pokes engine internals directly:

```python
eng._home_cache = (time.monotonic() + 300.0, _sample_upstream_home())
eng._detail_cache["10001"] = (time.monotonic() + 300.0, dict(detail_payload))
eng._episodes_cache["10001"] = (time.monotonic() + 300.0, detail_payload["seasons"])
```

**Impact:** Any change to the gateway's adapter registry silently breaks three modules plus the perf harness. The direct-adapter path also bypasses the gateway's budget gate, breaker, and caching — the same class of problem as H-01/H-09, in the EI v3 pipeline.

**Proposed fix**

1. Expose a **public** gateway accessor for a gated call (e.g. `gateway.generate(task=..., ...)`) and migrate the three EI v3 call sites to it.
2. If a raw adapter is genuinely required (e.g. for a call shape the gateway does not model), add a public, documented `get_raw_adapter(provider_id)` method to the gateway rather than reading a private dict.
3. Add a public seeding/testing API on the engine (e.g. `seed_cache_for_test(payload)`) and use it in the perf harness instead of writing private attributes.
4. Add a lint rule (e.g. `ruff` `SLF001` private-member-access) to prevent reintroduction.

---

### M-13 — `get_draft` fabricates a draft from the published config

**Location:** `config/repository.py:652-666`

```python
if not snap.exists:
    published = self.get_published()
    return DraftConfigRecord(
        ...
        validationStatus="valid",
        config=published.config,
    )
```

When no draft document exists, the repository synthesizes one from the published config and marks it `validationStatus="valid"`.

**Impact:** The admin UI cannot distinguish "no draft exists" from "a draft exists and happens to equal published". An operator edits what they believe is the draft, and on publish the revision is recorded as a deliberate edit of a document that never existed. It also hides a genuinely missing draft, which may indicate a failed write.

**Proposed fix**

Return an explicit "no draft" signal. Two acceptable designs: (a) return `None` / `404` and have the caller treat the published config as the editing baseline; or (b) keep the current shape but set `validationStatus="synthesized"` (or add a `synthesized: true` field) so the UI can label it honestly. Prefer (a) plus a separate `GET /config/draft-or-published` convenience endpoint if the UI needs a baseline.

---

### M-14 — Global project-quota cooldown defeats per-model isolation

**Location:** `gateway/service.py:104` (`_project_quota_open_until`), `gateway/service.py:195-196` (the check), `gateway/service.py:308` (the per-model write), `gateway/service.py:310` (the global write)

```python
if now < self._project_quota_open_until:
    raise GatewayError(GatewayErrorKind.QUOTA_EXHAUSTED, ..., status_code=429)
```

A project-wide quota cooldown is applied *in addition to* the per-model breaker at `:311` (`self._model_open_until[model]`). The per-model path at `gateway/service.py:308` is the intended isolation mechanism; the global path at `:310` defeats it for any error that arrives without a model attribution.

**Impact:** One model's quota exhaustion can take down every other model — the opposite of the isolation the per-model breaker provides. The comment at `:307` explicitly states the isolation intent, so this is a gap between intent and implementation.

**Proposed fix**

Determine whether the global cooldown is needed at all. If it exists for provider-level quota responses that carry no model, keep it but scope it to the affected task/provider rather than the whole gateway, and shorten its default duration. Add a metric that counts global-cooldown rejections so the blast radius is observable.

---

### M-15 — `reset_session` does not clear the stream, stream-id, or marker caches

**Location:** `api.py:672-690` (what it clears) vs `api.py:569-571` (what it omits)

`reset_session` clears `_home_cache`, `_catalogue_cache`, `_detail_cache`, `_episodes_cache`, `_suggest_cache`, `_subtitle_cache`, `_sizes_cache`. It does **not** clear:

```python
self._stream_cache: Dict[Tuple[str, int, int], Tuple[float, List[Dict[str, Any]]]] = {}   # 569
self._stream_id_cache: Dict[Tuple[str, int, int], Tuple[float, str]] = {}                 # 570
self._marker_cache: Dict[Tuple[str, int, int], Tuple[float, Dict[str, Optional[int]]]] = {}  # 571
```

**Impact:** `reset_session` exists to recover from a broken upstream session. Leaving the stream caches populated means the recovery is incomplete: the first request after a reset can be served stale stream URLs from the pre-reset session. This is precisely the state the reset is meant to escape.

**Proposed fix**

Clear `_stream_cache`, `_stream_id_cache`, and `_marker_cache` in `reset_session`, under the same lock discipline as the other caches (`_meta_cache_lock` appears to guard them — confirm and use the correct lock).

**Verification**

Add a test that populates the three caches, calls `reset_session()`, and asserts all three are empty.

---

### M-16 — `get_instance` swaps the engine on proxy change without closing the old session

**Location:** `api.py:872-877`

```python
@classmethod
def get_instance(cls) -> "MovieBoxEngine":
    desired_proxy = proxy_config.get_proxy_url()
    with cls._instance_lock:
        if cls._instance is None or cls._instance.proxy_url != desired_proxy:
            cls._instance = MovieBoxEngine()
        return cls._instance
```

When the proxy configuration changes at runtime, a new engine replaces the old one with no `reset_session()` call. The old engine's HTTP session and connection pool are left to the garbage collector rather than being closed deterministically.

**Impact:** Connection/socket leak on every proxy rotation. Under sustained rotation this exhausts file descriptors and can destabilize the process. The old engine's in-flight requests are also abandoned mid-flight.

**Proposed fix**

Before replacing, call `cls._instance.reset_session()` (which closes the thread-local client per M-15's fix) and drain in-flight work, or explicitly close the old engine's client. Note that `reset_instance()` at `api.py:865-869` already does this correctly — mirror that behavior.

---

### M-17 — Admin session and API-key authentication use incompatible comparison semantics

**Location:** `security.py:137-139` (covered by C-01), `config/routes.py:175-184` (covered by C-03), `security.py:980-984`

The share-key comparison at `security.py:984` correctly uses `secrets.compare_digest`, but the admin-token comparison path is not shown to use a constant-time compare. A non-constant-time string comparison against a secret is theoretically vulnerable to timing analysis.

**Impact:** Low practical risk over a network, but it is a deviation from the pattern used elsewhere in the same codebase and is trivially fixed.

**Proposed fix**

Audit every secret comparison in `security.py` and `config/auth.py` and route them all through `secrets.compare_digest`. Fix as part of C-01 and C-03 to avoid a second pass over the same lines.

---

## Low

### L-01 — No CI pipeline

**Location:** repository root — no `.github/` directory exists

There are 37 test files and 277 passing tests, but nothing runs them automatically. The full suite takes ~48 s, so it is cheap enough to run on every push.

**Proposed fix**

Add `.github/workflows/ci.yml` that runs on push and pull request: install dependencies, run `pytest -q`, and run the linter and type checker introduced in L-05/L-06. Pin the Python version to the one from L-04.

---

### L-02 — `pytest` is not a declared dependency

**Location:** `requirements.txt` (no `pytest`); `readme.md:61-80` instructs running the suite

**Impact:** `readme.md:74-75` does tell the reader to `pip install pytest` separately, so the suite is runnable by hand — but nothing declares it for CI or for a repeatable environment, and `requirements.txt` is the only install path the README documents for everything else.

**Proposed fix**

Add a `requirements-dev.txt` containing `pytest` (plus the linter/type-checker from L-05/L-06) and reference it from the README. This also keeps `requirements.txt` clean for the Vercel/Railway runtime image.

---

### L-03 — `readme.md` documents 15 endpoints; the API exposes 85

**Location:** `readme.md:166-180` (endpoint table) vs the 85 routes inventoried across `api.py` (18), `config/routes.py` (20), `ai/routes.py` (8), `ai/tts.py` (1), `analytics/routes.py` (2), `notifications_intel/routes.py` (2), `ei/routes.py` (12), `ei/v3_routes.py` (14), `inbox_resolver.py` (4), `segments/routes.py` (1), `updates.py` (3)

The README has **zero** mentions of `/ei`, `/ai`, `/analytics`, `/notifications`, `/config`, `/segments`, or `/api/inbox`. Seventy routes are undocumented.

**Impact:** New contributors and API consumers work from a document that describes less than a fifth of the surface. The undocumented areas include the entire admin control plane (C-01, C-03) and the EI v3 pipeline (M-05, M-10, M-11).

**Proposed fix**

Regenerate the endpoint table from the live app's OpenAPI schema (`app.openapi()`) and commit the result, with a CI check (L-01) that fails when the committed table drifts from the app. Group the table by area: Public / Client API / Admin / Internal (cron, EI v3).

---

### L-04 — No dependency lockfile and no Python version pin

**Location:** `requirements.txt`; `vercel.json`; `railway.json`

`requirements.txt` uses ranges (e.g. `fastapi>=0.115,<0.116`), and the `<0.116` cap was introduced deliberately in commit `ffc0e2e`. There is no lockfile and no `python_requires` / `.python-version` file.

**Impact:** Builds are not reproducible. The deliberately narrow FastAPI cap is a signal that a newer FastAPI breaks something, but nothing enforces the pin beyond that one range. A dependency resolving to a different patch release can change behavior between the Vercel and Railway deployments of the same commit.

**Proposed fix**

Pin the Python version (add `.python-version` and a `requires-python` declaration). Generate a lockfile (`uv.lock` or `pip-compile` output committed as `requirements.lock`) and have the deployment configs install from it. Confirm the deployment platform supports the chosen lockfile format before committing to it.

---

### L-05 — No linter or formatter configuration

**Location:** repository root — no `ruff.toml`, `.flake8`, `setup.cfg`, or `pyproject.toml`

**Impact:** Style is enforced only by review. The codebase already mixes conventions.

**Proposed fix**

Add `ruff` configuration (format + a focused lint rule set) and wire it into CI (L-01). Enable `SLF001` (private-member access) specifically, given M-12.

---

### L-06 — No type checker configured

**Location:** repository root; `gateway/models.py` uses `# type: ignore[arg-type]` at `gateway/service.py:907`

**Impact:** The `type: ignore` at `gateway/service.py:907` is a symptom of the `TaskKind` / route-table drift described in M-08. A type checker would surface that class of issue.

**Proposed fix**

Add `mypy` (or `pyright`) in a non-blocking mode first, so the existing baseline is recorded; then make it blocking for the modules you touch. Fix M-08's root cause before turning on strict checking around the gateway.

---

### L-07 — `/health` is static but is the Railway deploy healthcheck

**Location:** `api.py:3524-3526`; `railway.json` (`"healthcheckPath": "/health"`)

```python
@app.get("/health")
def health():
    return {"status": "ok"}
```

**Impact:** Railway restarts the service when `/health` fails, but the endpoint cannot fail — it always returns `200`. A wedged upstream, an exhausted Firestore quota, or a broken Gemini adapter is invisible to the platform's restart policy.

**Proposed fix**

Keep a cheap liveness endpoint at `/health` (process is up) and add a separate readiness endpoint (`/health/ready` or `/readyz`) that checks the dependencies that would make the service non-functional. Point Railway's `healthcheckPath` at the readiness endpoint. Note that the Vercel deployment has no equivalent hook, so readiness must also be exercised by the mobile client's first request.

---

### L-08 — No logging configuration

**Location:** repository-wide — `grep -rn "basicConfig\|dictConfig\|LOG_LEVEL"` returns nothing

The codebase calls `logging.getLogger(...)` in many modules, but nothing configures handlers, levels, or format. `X-Request-Id` **is** returned as a response header (`api.py:224-230`), so the correlation ID exists — it just may not appear in the emitted logs.

**Impact:** On a serverless platform, unconfigured loggers may emit nothing, or default to WARNING on stderr. Debugging a production issue requires log-level configuration that has to be added ad hoc at deploy time.

**Proposed fix**

Add a single `logging_config.py` module that calls `dictConfig` at import, reads `LOG_LEVEL` from the environment, and includes the request ID in the formatter via a `contextvars` filter. Set `LOG_LEVEL` on both deployment targets and add it to `.env.example`.

---

### L-09 — Rate limits are process-local

**Location:** `security.py:40` (`_guest_rate_buckets`), `security.py:468-471` (its bulk clear), `config/auth.py:24` (`_rate_buckets`)

Both are in-memory dicts with a lock.

**Impact:** On Vercel, each serverless instance has its own bucket, so the effective limit is multiplied by the instance count and is not deterministic. A client can bypass the limit by being routed to different instances. The same applies to the gateway's daily token counters (`gateway/service.py`), the per-model breakers, and the response cache — all process-local, all ineffective as global controls across a serverless fleet.

**Proposed fix**

Move rate limiting and the gateway's quota/breaker state to a shared store (Redis, or Firestore with transactional increments). At minimum, document the serverless limitation in the README so the limits are not mistaken for hard guarantees. If the shared store is out of scope now, add a comment at each state declaration stating it is per-instance.

---

### L-10 — Unhandled-exception handler leaks exception type and request path

**Location:** `api.py:118-129`

```python
"message": f"Backend failed with {type(exc).__name__} on {request.url.path}. Live settings were not modified.",
```

**Impact:** Low — the handler does not leak the message, stack, or values, and the `logger.exception` call already records the detail server-side. But the exception *class name* plus the path is disclosed to unauthenticated callers, which helps an attacker fingerprint the stack (e.g. `KeyError` vs `ValidationError` vs `FirestoreDeadlineExceeded`).

**Proposed fix**

Return a generic message (`"Backend failed. Live settings were not modified."`) and keep the type and path in the server log only. Preserve the request ID in the response so a user can quote it and support can find the matching log line — that turns a security fix into a better support experience.

---

### L-11 — `CONTRIBUTING.md` references a `verify.py` that does not exist

**Location:** `CONTRIBUTING.md:22`, `CONTRIBUTING.md:38`; `verify.py` is absent from the repository

It also points at an upstream repository's issue tracker rather than this project's.

**Proposed fix**

Replace `python verify.py` with the actual command (`python -m pytest -q`), and correct the issue-tracker link to this repository. Verify the rest of the setup instructions in that file against the actual layout while you are there.

---

### L-12 — `.env.example` is missing 16 runtime environment variables

**Location:** `.env.example`

Missing variables, confirmed absent:

| Variable | Consumed at | Purpose |
|---|---|---|
| `CRON_SECRET` | `ei/v3_routes.py:239` | gates the EI v3 cron trigger (M-05) |
| `LATERBOX_SHARE_METADATA_KEY` | `security.py:976` | website share-metadata fetch (M-06) |
| `MOVIEBOX_HTTP_BACKEND` | `api.py:568` | selects `httpx` vs `curl_cffi` |
| `GEMINI_TTS_MODEL` | `ai/tts.py:85` | TTS model override |
| `LATERBOX_EI_V3_CATALOG_CACHE_TTL_SEC` | `ei/v3_repository.py:50` | catalog cache TTL |
| `LATERBOX_EI_V3_USER_CACHE_TTL_SEC` | `ei/v3_repository.py:49` | user-state cache TTL |
| `LATERBOX_EI_V3_INDEX_CACHE_TTL_SEC` | `ei/v3_repository.py:51` | index cache TTL |
| `LATERBOX_EI_V3_INDEX_COOLDOWN_SEC` | `ei/v3_catalog.py:804` | passive-index write cooldown |
| `LATERBOX_EI_V3_STREAM_OUTCOME_COOLDOWN_SEC` | `ei/v3_ingestion.py:177` | stream outcome cooldown |
| `LATERBOX_DISABLE_PASSIVE_CATALOG_INDEX` | `ei/v3_catalog.py:828` | disables passive indexing |
| `LATERBOX_ANALYTICS_OVERVIEW_CACHE_TTL_SEC` | `analytics/repository.py:1422` | overview cache TTL |
| `LATERBOX_GITHUB_TOKEN` | `updates.py:370` | GitHub API token |
| `LATERBOX_PUBLIC_SITE_URL` | `security.py:171` | public site URL |
| `LATERBOX_FIRESTORE_TRANSPORT` | `config/repository.py:407`, `ei/repository.py:394` | Firestore transport selection |
| `FIREBASE_CREDENTIALS_JSON` | `config/auth.py:66`, `config/service.py:205` | inline service-account JSON |
| `GOOGLE_APPLICATION_CREDENTIALS` | `config/service.py:206` | application default credentials path |

**Proposed fix**

Add all sixteen to `.env.example` with a one-line description, a safe default where one exists, and an explicit note where an unset value must fail closed (per M-05 and M-06). Group them by subsystem to match the code layout.

### L-13 — `docs/remote-control-plane.md` documents a `--grant` flag the admin script does not accept

**Location:** `docs/remote-control-plane.md:37`; `scripts/provision_admin.py:24-30`

The doc's provisioning snippet is:

```
python3 scripts/provision_admin.py --email admin@example.com --grant
```

The script's argument parser defines only `--email`, `--uid`, and `--revoke` (`scripts/provision_admin.py:24-30`). There is no `--grant` flag — granting is the default behavior, and `--revoke` is the opt-out. Passing `--grant` therefore fails with `unrecognized arguments: --grant`.

**Impact:** An operator following the documented command gets an argparse error and no admin claim is created. The failure is loud, so it wastes time rather than causing a silent security hole — but it blocks a documented operational procedure.

**Proposed fix**

Choose one and make the code and the doc agree:

1. **Add the flag** — accept `--grant` as an explicit, mutually-exclusive counterpart to `--revoke`, so the intent is stated on the command line. This is the clearer option.
2. **Fix the doc** — drop `--grant` from the snippet and state that granting is the default.

While there, note in the doc that the script requires Firebase Admin credentials and that the granted claim is `admin`.

**Verification**

```bash
python scripts/provision_admin.py --help
```

Add a smoke test that parses `--email user@example.com --grant` and asserts it exits `0` with no `unrecognized arguments` error (use `--help`-style parsing only — never contact Firebase in a unit test).

---

## Appendices

### A. Firestore collection inventory (actual, from code)

| Collection / path | Prefix-aware | Source |
|---|---|---|
| `{prefix}_config` (docs `published`, `draft`) | yes | `config/repository.py:605` |
| `{prefix}_config_revisions` (doc `{revision}`) | yes | `config/repository.py:608` |
| `{prefix}_config_audit` (doc `{eventId}`) | yes | `config/repository.py:611` |
| `{prefix}_analytics_events` | yes | `analytics/repository.py:1055` |
| `{prefix}_analytics_daily` | yes | `analytics/repository.py:1056` |
| `{prefix}_analytics_installs` | yes | `analytics/repository.py:1057` |
| `{prefix}_analytics_live_sessions` | yes | `analytics/repository.py:1058` |
| `{prefix}_analytics_session_windows` | yes | `analytics/repository.py:1059` |
| `{prefix}_ei_v3_catalog` (docs `shard_00`…`shard_07`, each with a `records` subcollection) | yes | `ei/v3_repository.py:47,151-157` |
| `notification_events_dedup` | **no** | `notifications_intel/repository.py:454` |
| `notification_daily` | **no** | `notifications_intel/repository.py:455,591` |

Prefix default: `laterbox` (`config/repository.py:400`).

### B. Route inventory (85 total)

| Module | Count | Path prefix |
|---|---|---|
| `api.py` | 18 | `/`, `/home`, `/movies`, `/tv-series`, `/search`, `/detail`, `/episodes`, `/api/stream`, `/health`, `/diagnostics` |
| `config/routes.py` | 20 | `/config` |
| `ei/v3_routes.py` | 14 | `/ei/v3` |
| `ei/routes.py` | 12 | `/ei` |
| `ai/routes.py` | 8 | `/ai` |
| `inbox_resolver.py` | 4 | `/api/inbox` |
| `updates.py` | 3 | `/updates` |
| `analytics/routes.py` | 2 | `/analytics` |
| `notifications_intel/routes.py` | 2 | `/notifications` |
| `segments/routes.py` | 1 | `/segments` |
| `ai/tts.py` | 1 | `/api/assistant` |

No `PATCH` route exists anywhere in the codebase.

### C. Verification commands

```bash
# full suite (baseline: 277 passed, 2 warnings in ~48s)
python -m pytest -q

# targeted
python -m pytest -q tests/test_security.py -k admin
python -m pytest -q tests/test_tts.py
python -m pytest -q tests/ -k "notification"
python -m pytest -q tests/ -k "stream"
python -m pytest -q tests/ -k "home"
python -m pytest -q tests/ -k "admin_session or config_auth"
```

### D. Guardrails for the implementing agent

- **Do not** change any public route path, request shape, or response shape. The mobile client depends on them; every change here is internal behavior only.
- **Do not** introduce a dependency without adding it to `requirements.txt` and checking it is compatible with the pinned FastAPI range (L-04).
- **Do not** log, print, or commit secret values. `api.py:253-255` contains upstream signing keys that are identical to the public upstream `walterwhite-69/Moviebox-API` — treat them as public upstream artifacts, not secrets, and do not reproduce their values in commits, logs, or new documentation.
- **Do not** add comments to code. This repository's style is self-documenting; use clear names instead.
- **Do not** delete a cache without replacing its invalidation behavior. Several findings (H-06, H-08, M-15) are cache-correctness fixes, and naive removal trades one bug for a performance regression.
- **Do not** change the `firestore.rules` catch-all deny. It is the actual control; the explicit blocks above it are redundant (M-04).
- **Prefer** failing closed over failing open wherever a credential is absent — see C-01, M-05, M-06.
- **Verify** with the targeted test for each finding, then the full suite, before moving to the next ID.

### E. Suggested execution order

1. **C-01, C-02, C-03** — auth and data-loss fixes. Highest impact, smallest diffs.
2. **H-02, H-03, H-04, H-07** — input handling and error propagation. Self-contained.
3. **H-01, H-09** — together; they share the gateway integration seam. Do them as one change.
4. **H-05, H-06, H-08, M-15, M-16** — cache and side-effect correctness, all in `api.py`/`ai/tts.py`.
5. **M-01, M-02** — notifications module, in one change.
6. **M-03, M-04, L-03, L-11, L-12, L-13** — documentation and templates, in one change. These are safe to do in parallel with the code work.
7. **M-05 … M-17** — medium band, one finding per commit.
8. **L-01, L-02, L-04 … L-09** — tooling and infrastructure. Add CI last so it runs on everything above it.

### F. Known-good state to preserve

- `277 passed, 2 warnings` on the baseline commit. Any change that reduces this count has introduced a regression.
- The two warnings are pre-existing; do not chase them unless a finding above explicitly calls for it.
- `scripts/perf_harness.py` depends on private engine attributes (M-12). If M-12 is implemented, update the harness in the same commit.
