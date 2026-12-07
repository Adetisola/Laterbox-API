"""Server-only Supabase Data API transport; no Firebase writes or new SDK."""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import time
import threading
import zlib
from functools import lru_cache
from urllib.parse import urlsplit


logger = logging.getLogger("laterbox.observability")


def settings():
    url = os.getenv("LATERBOX_TELEMETRY_SUPABASE_URL", "").rstrip("/")
    key = os.getenv("LATERBOX_TELEMETRY_SUPABASE_SECRET_KEY", "")
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path:
        raise RuntimeError("telemetry HTTPS URL is not configured")
    if not key.startswith("sb_secret_"):
        raise RuntimeError("telemetry secret key is not configured")
    return url, key


@lru_cache(maxsize=1)
def client():
    import httpx
    return httpx.Client(timeout=httpx.Timeout(1.5, connect=0.75), follow_redirects=False,
                        limits=httpx.Limits(max_connections=8, max_keepalive_connections=4))


def rpc(name, data):
    url, key = settings()
    response = client().post(f"{url}/rest/v1/rpc/{name}", headers={"apikey": key}, json=data)
    response.raise_for_status()
    return response.json()


def _deliver_batch(records):
    import httpx
    start = time.perf_counter_ns()
    cpu_start = time.thread_time_ns()
    for attempt in range(2):
        try:
            result = rpc("laterbox_ingest_traces", {"records": records})
            if result != len(records):
                raise RuntimeError("unexpected telemetry acknowledgement")
            elapsed = time.perf_counter_ns() - start
            for record in records:
                logger.info("telemetry_ack %s batch_wall_ns=%d batch_cpu_ns=%d attempts=%d batch_count=%d",
                            record["trace_id"], elapsed, time.thread_time_ns()-cpu_start, attempt + 1, len(records))
            return
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 1:
                raise
            time.sleep(0.05)


def fallback(record):
    raw = json.dumps(record, separators=(",", ":"), ensure_ascii=True).encode()
    encoded = base64.b64encode(zlib.compress(raw)).decode("ascii")
    digest = hashlib.sha256(raw).hexdigest()
    chunks = [encoded[i:i+6000] for i in range(0, len(encoded), 6000)]
    for i, chunk in enumerate(chunks):
        logger.warning("telemetry_fallback %s %d/%d %s %s", record["trace_id"], i+1,
                       len(chunks), digest, chunk)


_batch_lock = threading.Lock()
_pending = None


class _Batch:
    def __init__(self):
        self.records = []
        self.bytes = 0
        self.done = threading.Event()
        self.error = None


def deliver(records):
    """Bounded 5ms coalescing; every caller waits for its batch acknowledgement."""
    global _pending
    size = sum(len(json.dumps(r, separators=(",", ":")).encode()) for r in records)
    with _batch_lock:
        batch = _pending
        leader = (batch is None or len(batch.records) + len(records) > 32
                  or batch.bytes + size > 2_000_000)
        if leader:
            batch = _pending = _Batch()
        batch.records.extend(records)
        batch.bytes += size
    if leader:
        try:
            time.sleep(0.005)
            with _batch_lock:
                if _pending is batch:
                    _pending = None
            _deliver_batch(batch.records)
        except BaseException as exc:
            batch.error = type(exc).__name__
            raise
        finally:
            batch.done.set()
    else:
        # Avoid retaining an unbounded number of request threads on an unhealthy sink.
        if not batch.done.wait(12):
            raise RuntimeError("telemetry batch acknowledgement timed out")
        if batch.error:
            raise RuntimeError("telemetry batch delivery failed")
