# Laterbox observability (PR follow-up)

## Scope and safety

A dedicated Supabase project receives opt-in, unsampled request traces and measured stage spans from the existing FastAPI process. Firebase remains the application database. No telemetry writes are added to Firestore. No Supabase Auth or new Python SDK is required. Profiling defaults OFF.

A trace has a UUID, runtime, deployment, region, instance ID/sequence, route template, HTTP method/status, timestamps, observed request/response bytes, process RSS, active requests at start, error class, synchronous CPU spans, asynchronous wall spans, existing Firestore operation counters and selected upstream/AI events. It does not contain request/response bodies, query strings, raw URL paths, headers, tokens, user IDs or prompts. The shared v1 JSON record is intended as a cross-runtime contract; a Worker producer has not been implemented.

## Accuracy contract

- thread_time_ns measures CPU on the calling thread; synchronous spans record inclusive and exclusive CPU. Nested child time is subtracted only on the same thread. Explicit executor submissions in the API and chat orchestrator propagate the trace context.
- Async function spans record elapsed time, NOT CPU. Synchronous instrumented stages inside them do measure CPU. Uninstrumented code and library/native worker threads are not fully attributable. Process CPU is a diagnostic, not per-request CPU or billed Vercel CPU.
- Request/body timings are observed ASGI timings; request bytes are consumed bytes, not the full Content-Length. Final body send and ASGI completion are recorded separately; completed Starlette background tasks are included. Detached work, hard kills, upstream CDN hits and work outside this process can escape tracing.
- Firestore counts reflect existing explicitly instrumented operations, not an authoritative billing ledger. AI usage reflects gateway accounting; direct calls that bypass it are not automatically counted. Cache measurements are limited to the instrumented paths. There is no fabricated measurement of missing stages.
- A bounded trace supports up to 4096 spans, 1024 Firestore series and 1024 events. Overflow is explicit in dropped counters. Large/long workloads may require tighter instrumentation or a different storage design. Full coverage means no sampling, not a guarantee that every function, native instruction, or request termination is observable.
- Transport uses the existing httpx package, a pooled HTTPS client, short timeouts, two bounded attempts for transient failures, a 5 ms coalescing window, and transactional idempotent acknowledgements. Export runs after ASGI completion and may still add billed invocation duration/CPU. Export costs are logged separately as batch CPU/wall time, not added to application stages. Timeouts are per HTTP operation, not a strict end-to-end deadline.
- Start/ack logs and compressed, checksummed fallback chunks support recovery and detecting gaps. A hard termination can lose both the trace and fallback; Vercel log retention/truncation can also prevent recovery. This is not an exactly-once durable delivery guarantee. A durable queue would be necessary for a stronger guarantee, and even that cannot capture events never emitted.

## Deployment

1. Create a dedicated Supabase project (for example laterbox-observability), with a region close to the API's actual deployment region. Do not reuse the application database. Apply the migration in supabase/migrations using the Supabase CLI or SQL Editor, then apply supabase/observability_hosted_setup.sql to enable pg_cron and create the private archive bucket. Verify Data API exposure of public and the service-role grants. No anon/authenticated grants are required. The SQL uses SECURITY INVOKER and RLS; the secret key belongs only in trusted server-side configuration.
2. Configure Vercel environment variables LATERBOX_TELEMETRY_SUPABASE_URL (HTTPS project URL) and LATERBOX_TELEMETRY_SUPABASE_SECRET_KEY (new sb_secret_ key, passed only via apikey). Never use a publishable key or expose the secret in clients/logs. Set LATERBOX_CPU_PROFILING_ENABLED=1 in a preview deployment first.
3. Exercise routes and confirm persisted traces, start/ack log pairs, status/body/route parity and measured stage coverage. Check database usage and compare latency, invocation duration and Active CPU with profiling off versus on. Enable production only after verifying impact. Disable with the flag and redeploy if overhead or ingestion pressure is unacceptable.
4. Existing Firebase admins may call GET /config/v1/admin/observability/summary?hours=24 (1–168 hours). This returns route-level request/error counts and latency percentiles, stage-level measured CPU/latency, and Firestore counters from raw records. Historical hourly route and stage aggregates are accessible to trusted SQL operators; no admin frontend is included.
5. Hourly rollup processing runs every five minutes and handles at most 5000 pending traces per execution. Each row is counted once transactionally, including late arrivals. Monitor pending rows and increase scheduling capacity only if required. Aggregates expire after 180 days. UUID receipts are kept to prevent late replay after raw archival; their growth must be monitored.
6. Retain raw data for 30 days by default (storage permitting). There is no age-only automatic deletion. Run the archival command below from a trusted host via cron or manually; it only deletes eligible rows after verifying the private compressed archive. Review actual database/index/storage usage first; do not assume the free plan can retain 30 days at real traffic. The archive script handles one bounded batch per run. Never run against an unrelated Supabase project.

```bash
# Dry run, no upload/delete
python scripts/telemetry_maintenance.py archive --days 30
# Explicitly upload, verify hash, then delete archived rows
python scripts/telemetry_maintenance.py archive --days 30 --confirm
# Recover fallback records from previously exported Vercel runtime logs
python scripts/telemetry_maintenance.py recover runtime-logs.jsonl
```

Capture runtime logs before Vercel retention expires. The recovery command reports starts without observed acknowledgement/recovery, but gaps in the input logs mean this is only an observed lower bound. A successful RPC is not proof that all started requests reached it.

## Verification

- Run python -m pytest -q tests/test_observability.py and the full test suite. Run python scripts/bench_observability.py for local per-span overhead (not end-to-end Vercel overhead). Middleware GZip CPU is captured when the installed Starlette exposes apply_compression (verified on 0.46.2); pre-encoded catalogue GZip is timed separately.
- In an isolated local PostgreSQL instance with Supabase-compatible roles, apply the migration then run supabase/observability_test.sql. Tests check permissions, replay, rollups and archive semantics. Hosted Supabase Data API, Cron and Storage still require a real-project smoke test.
- Consulted Supabase API keys, Data API, RLS, securing API, database functions, Cron and Storage documentation. Current changelog markdown endpoint was unavailable.

## Migration decision

Compare total measured exclusive CPU by route/stage, invocation counts, percentiles and cache behavior, alongside Vercel's aggregate Active CPU. Do not infer cost from wall time or process CPU per request. Port the high-total-CPU pure compute stages only after fixing the catalogue correctness issues and validating output parity. Cloudflare native CPU accounting will be distinct from Python thread CPU.
