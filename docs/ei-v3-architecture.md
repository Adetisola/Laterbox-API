# Laterbox Experience Intelligence 3.0 — Architecture & Migration Assessment

## 1. Existing EI 2.0 Architecture Assessment

### What Can Be Retained
- **Model Gateway (`gateway/`)**: Multi-task routing, circuit breakers, concurrency semaphores, single-flight coalescing, in-memory response caching, Decision 1 REST validation (`POST /v1beta/decisions`), token/cost accounting, and secret redaction.
- **Remote Control Plane (`config/`)**: Firestore-backed draft/publish configuration, `IntelligenceGatewayControlConfig` overrides (hidden from unprivileged client `/config/v1/published` responses), and `/config/v1/admin/ei/overview`.
- **Account Sync & Storage Primitives (`ei/repository.py`)**: Cross-device library/watchlist/history/collection/preference sync (`/ei/v2/sync/push`, `/ei/v2/sync/pull`, `/ei/v2/sync/link-guest`), Firestore REST transport optimizations (`db.get_all`, bounded write batches), and bounded instance-local profile caches.
- **Android Execution Layer**: `IntelligenceSignalLogger` Room persistence (`IntelligenceSignalEntity`), `PlaybackProgressClassifier` (authoritative completion states), `SmartAutoplayController` + IntroDB/SkipDB segment safety guards, offline fallback rails, and UI surfaces.

### What Must Change
- **Stop using Android/Python deterministic genre math as the primary decision-maker**: EI 2.0 expects Android to submit up to 120 `candidates` in `POST /ei/v2/recommendations`, ranks them deterministically in Python/Kotlin (`_score_deterministic_candidate`), and asks Gemini only to adjust the top 10–16 scores.
- **Remove unnecessary `LOCAL_ONLY` restrictions and raw search stripping**: `ExperienceSignalType` currently marks `TITLE_SELECTED`, playback interactions (`PLAYBACK_PAUSED`, `PLAYBACK_RESUMED`, `PLAYBACK_SEEKED`, `STORY_COMPLETED`, `EPISODE_COMPLETED`, `EPISODE_RESUMED`), and recommendation interactions (`RECOMMENDATION_SHOWN`, `RECOMMENDATION_SELECTED`, `RECOMMENDATION_IGNORED`) as `isLocalOnly = true`, while `logSearch()` hashes Movies search queries into `safeSearchTargetKey`.
- **Isolate per-model Gemini quota errors in `ModelGateway`**: Single-model 429 quota errors previously opened `_project_quota_open_until` globally and skipped configured `fallbackModels`. Live testing against the Gemini API showed `gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-decision-1`, and `gemini-embedding-001` (`256`-dim) succeeded HTTP 200 while `gemini-4-hydrogen` intermittently returned per-model HTTP 429/503 on the test key tier.

### What Is Missing
- **Cloud Catalog Understanding & Index**: No sharded Firestore catalog index or hybrid keyword/facet + Gemini semantic embedding (`gemini-embedding-001`, 256-dim) retrieval exists on the backend; the cloud cannot discover or reason over catalog titles without client-sent candidate arrays.
- **Cloud Homepage Composition & Persisted Snapshots**: No `/ei/v3/compose` contract, persisted per-user snapshot with TTL/stale-while-revalidate, or Firestore-backed distributed single-flight refresh lease safe for Vercel serverless execution.
- **Feedback & Impression Loop**: No `/ei/v3/feedback` ingestion connecting `recommendationId` + `strategy` impressions to opens, dismissals, watch duration, and completion metrics.
- **Authoritative Cloud Personalization Consent**: No dedicated `cloudPersonalizationConsent` (`default = true` for new installations, respecting prior opt-outs, independent from `assistantPersonalContextEnabled`), server-side consent enforcement, or full v3 cascade deletion tracking.

---

## 2. EI 3.0 Target Architecture (4 Layers)

1. **Android Behavioural Signal Collection (`IntelligenceSignalLogger` + `EiSyncCoordinator` + WorkManager)**
   - Captures comprehensive Movies & Library search queries (raw text when `cloudPersonalizationConsent = true`), discovery clicks/surfaces/filters, playback telemetry (distinguishing active watch time vs buffer/idle/seek), download events, session transitions, and recommendation impressions/outcomes.
   - Reliable persistent queue with partial-batch acknowledgements, retries with exponential backoff and jitter, and consent/opt-out enforcement.

2. **Cloud Event Ingestion & Understanding (`POST /ei/v3/ingest`, `/ei/v3/understanding`, `POST /ei/v3/consent`, `DELETE /ei/v3/account/data`)**
   - `/ei/v3/ingest` validates, enforces authoritative consent, deduplicates by `eventId`, persists signals in batched Firestore writes, sets dirty flags on profile/composition snapshot, and returns immediately (no inline Gemini calls; Vercel serverless safe).
   - Asynchronous refresh (via WorkManager / explicit `refresh=1` / protected `/ei/v3/internal/cron`) updates `UserUnderstandingProfileV3` (long-term tastes, recent shifts, session intent, explicit likes/dislikes, avoidance, exploration appetite, confidence, evidence refs).
   - Sharded Firestore catalog index (`laterbox_ei_catalog_shards`) fed asynchronously from `/home`, `/movies`, `/tv-series`, `/search`, and `/detail/{subject_id}` keeps catalog retrieval within 1–3 Firestore reads + bounded instance-local memory caches.

3. **Gemini-Powered Intelligence & Cloud Composition (`POST /ei/v3/compose`, `POST /ei/v3/feedback`)**
   - **Verified Live Task Routes**:
     - `user_understanding`: `gemini-4-hydrogen` (fallback: `gemini-3.5-flash-lite`, `gemini-3.8-flash`) for deep user taste synthesis & reconstruction.
     - `catalogue_enrichment`: `gemini-4-hydrogen` (fallback: `gemini-3.5-flash-lite`, `gemini-3.8-flash`) for semantic content analysis.
     - `homepage_composition`: `gemini-3.5-flash-lite` (fallback: `gemini-3.8-flash`) for cloud homepage composition, rail selection, strategy diversity, and concise reasoning.
     - `routine_extraction`: `gemini-3.5-flash-lite` (fallback: `gemini-3.8-flash`, `gemini-flash-lite-latest`) for lightweight signal/incremental extraction.
     - `decision_validation`: `gemini-decision-1` for structured candidate/relevance/safety validation.
     - `semantic_embedding`: `gemini-embedding-001` (`outputDimensionality = 256`) for semantic catalog & query retrieval.
   - Structured JSON validation rejects unknown content IDs or malformed outputs and retains the last known-good snapshot rather than overwriting valid state.

4. **Android Delivery, Caching & Fallback (`HomepageComposer` + `MoviesHomeViewModel`)**
   - Serves cached v3 `HomepageCompositionV3` snapshot immediately, schedules non-blocking background WorkManager refreshes only when dirty/stale, and falls back strictly in order: valid cached cloud snapshot -> stale cached cloud snapshot -> lightweight local deterministic fallback -> graceful empty state.

---

## 3. API Versioning & `/ei/v2/*` Deprecation Policy

- `/ei/v2/signals/batch`, `/ei/v2/understanding/*`, `/ei/v2/media/*`, `/ei/v2/recommendations`, `/ei/v2/sync/push`, `/ei/v2/sync/pull`, `/ei/v2/sync/link-guest`, `/ei/v2/account/data`, and `/ei/v2/assistant/context` remain active and response-compatible for existing installed Android clients.
- New EI 3.0 clients route behavioural ingestion, consent, composition, feedback, and v3 user understanding through `/ei/v3/*` while continuing to use `/ei/v2/sync/*` for cross-device library/watchlist/history/collection/preference synchronization.
- **Deprecation Policy**: `/ei/v2/recommendations` and `/ei/v2/signals/batch` will only be marked deprecated after Control Centre telemetry confirms majority adoption of EI v3-capable Android builds (`minSupportedVersionCode`), followed by a minimum 90-day compatibility window before sunsetting.
