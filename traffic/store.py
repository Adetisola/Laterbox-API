"""Two-tier lightweight traffic aggregation store.

Architecture:
1. Worker-local bounded memory buffer (~1 us per HTTP request, lock-light, fail-open).
2. Shared local SQLite WAL database aggregating across all Uvicorn worker processes in
   a container (flushed every 5s + on graceful shutdown via atexit).
3. Leader-elected periodic Firestore rollup flush (at most 1 hour doc + 1 day doc + 1 meta doc
   per 60s when traffic occurred, 35-day expireAt TTL, zero per-request Firestore writes).

Disjoint accounting lifecycle prevents double-counting:
  in-memory buffer (M) -> SQLite traffic_cloud_pending (P) -> Firestore committed docs (C)
When querying the local environment, reads combine C + P + M (or local SQLite authoritative
table + M when Firestore is unavailable/unconfigured). When querying another environment
(e.g., staging from prod Control Centre), reads C only from Firestore.
"""

from __future__ import annotations

import atexit
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

from traffic.classifier import ClassifiedRoute, classify_request, resolve_deployment_environment
from traffic.models import (
    COVERAGE_EXPLANATION,
    EXCLUDED_CATEGORY_DEFINITIONS,
    FIRESTORE_TTL_DAYS,
    LATENCY_HISTOGRAM_BOUNDS_MS,
    RETENTION_DAYS,
    SERVICE_DEFINITIONS,
    SERVICE_DEF_BY_ID,
    STATUS_CLASSES,
    STALE_THRESHOLD_MS,
    TrafficEnvironment,
    TrafficRange,
    empty_histogram,
    estimate_histogram_p95_ms,
    latency_bucket_index,
    merge_histograms,
    status_code_to_class,
)

logger = logging.getLogger("laterbox_traffic_store")

MAX_PENDING_MEMORY_KEYS = 4096
DEFAULT_LOCAL_FLUSH_SEC = 5.0
DEFAULT_CLOUD_FLUSH_SEC = 60.0
CLOUD_LEASE_TTL_MS = 90_000
RETENTION_CLEANUP_INTERVAL_SEC = 6 * 3600
REMOTE_READ_CACHE_TTL_SEC = 15.0

_SDK_SENTINEL = object()
_fb_firestore_mod: Any = _SDK_SENTINEL
_sdk_lock = threading.Lock()


def _get_fb_firestore() -> Any:
    global _fb_firestore_mod
    if _fb_firestore_mod is not _SDK_SENTINEL:
        return _fb_firestore_mod
    with _sdk_lock:
        if _fb_firestore_mod is _SDK_SENTINEL:
            try:
                from firebase_admin import firestore as fb_firestore

                _fb_firestore_mod = fb_firestore
            except Exception:  # pragma: no cover
                _fb_firestore_mod = None
    return _fb_firestore_mod


def _utc_now_ms() -> int:
    return int(time.time() * 1000)


def _iso_from_ms(ts_ms: Optional[int]) -> Optional[str]:
    if ts_ms is None or ts_ms <= 0:
        return None
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _minute_floor_ms(ts_ms: int) -> int:
    return (int(ts_ms) // 60_000) * 60_000


def _hour_doc_id(env: str, ts_ms: int) -> str:
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    return f"{env}_{dt.strftime('%Y%m%d%H')}"


def _day_doc_id(env: str, ts_ms: int) -> str:
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    return f"{env}_{dt.strftime('%Y%m%d')}"


def _has_firestore_creds() -> bool:
    return bool(
        os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
        or os.environ.get("FIREBASE_CREDENTIALS_JSON", "").strip()
        or (
            os.environ.get("FIREBASE_PROJECT_ID", "").strip()
            and os.environ.get("FIREBASE_CLIENT_EMAIL", "").strip()
            and os.environ.get("FIREBASE_PRIVATE_KEY", "").strip()
        )
    )


def _default_db_path(env: TrafficEnvironment) -> str:
    configured = os.environ.get("LATERBOX_TRAFFIC_DB_PATH", "").strip()
    if configured:
        return configured
    preferred_dir = Path("/var/lib/laterbox")
    try:
        if preferred_dir.exists() and os.access(preferred_dir, os.W_OK):
            return str(preferred_dir / f"traffic-{env}.db")
    except OSError:
        pass
    return str(Path(tempfile.gettempdir()) / f"laterbox-traffic-{env}.db")


def _range_spec(range_key: TrafficRange, now_ms: int) -> Tuple[int, int, int]:
    """Returns (bucket_ms, bucket_count, aligned_start_ms) for the requested window."""
    if range_key == "1h":
        bucket_ms = 60_000  # 1m
        count = 60
    elif range_key == "24h":
        bucket_ms = 300_000  # 5m
        count = 288
    elif range_key == "7d":
        bucket_ms = 3_600_000  # 1h
        count = 168
    else:
        bucket_ms = 3_600_000  # 1h
        count = 720
    aligned_end_ms = ((now_ms // bucket_ms) + 1) * bucket_ms
    aligned_start_ms = aligned_end_ms - count * bucket_ms
    return bucket_ms, count, aligned_start_ms


def _empty_stat_slot() -> List[Any]:
    # [count, latency_sum_ms, latency_max_ms, hist_list]
    return [0, 0.0, 0.0, empty_histogram()]


def _merge_stat_slot(
    target: List[Any],
    count: int,
    latency_sum_ms: float = 0.0,
    latency_max_ms: float = 0.0,
    hist: Optional[List[int]] = None,
) -> None:
    target[0] += int(count or 0)
    target[1] += float(latency_sum_ms or 0.0)
    if float(latency_max_ms or 0.0) > target[2]:
        target[2] = float(latency_max_ms or 0.0)
    if hist:
        merge_histograms(target[3], hist)


def _decode_hist(raw: Any) -> List[int]:
    if isinstance(raw, list):
        out = empty_histogram()
        merge_histograms(out, [int(x or 0) for x in raw])
        return out
    if isinstance(raw, str) and raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                out = empty_histogram()
                merge_histograms(out, [int(x or 0) for x in parsed])
                return out
        except Exception:
            pass
    return empty_histogram()


def _parse_int_key(raw: Any) -> Optional[int]:
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _firestore_prefix() -> str:
    return (
        os.environ.get("LATERBOX_TRAFFIC_COLLECTION_PREFIX", "laterbox_traffic").strip()
        or "laterbox_traffic"
    )


def _safe_float_env(name: str, default: float, min_val: float, max_val: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(min_val, min(max_val, float(raw)))
    except ValueError:
        return default


def _extract_firestore_slot_payload(slot: Dict[str, Any]) -> Tuple[int, float, float, List[int]]:
    cnt = int(slot.get("c", 0) or 0)
    lsum = float(slot.get("ls", 0.0) or 0.0)
    lmax = float(slot.get("lm", 0.0) or 0.0)
    raw_h = slot.get("h")
    hist = empty_histogram()
    if isinstance(raw_h, dict):
        for k, v in raw_h.items():
            idx = _parse_int_key(k)
            if idx is not None and 0 <= idx < len(hist):
                hist[idx] += int(v or 0)
    elif isinstance(raw_h, list):
        merge_histograms(hist, [int(x or 0) for x in raw_h])
    return cnt, lsum, lmax, hist


class TrafficStore:
    """Thread-safe, multi-worker-aware traffic aggregator backed by SQLite WAL + optional Firestore."""

    def __init__(
        self,
        *,
        db_path: Optional[str] = None,
        environment: Optional[TrafficEnvironment] = None,
        local_flush_sec: Optional[float] = None,
        cloud_flush_sec: Optional[float] = None,
        enable_background_thread: bool = True,
        firestore_db_factory: Optional[Callable[[], Any]] = None,
        clock_ms: Callable[[], int] = _utc_now_ms,
    ) -> None:
        self._env: TrafficEnvironment = environment or resolve_deployment_environment()
        self._db_path = db_path or _default_db_path(self._env)
        self._local_flush_sec = (
            local_flush_sec
            if local_flush_sec is not None
            else _safe_float_env("LATERBOX_TRAFFIC_LOCAL_FLUSH_SEC", DEFAULT_LOCAL_FLUSH_SEC, 0.5, 60.0)
        )
        self._cloud_flush_sec = (
            cloud_flush_sec
            if cloud_flush_sec is not None
            else _safe_float_env("LATERBOX_TRAFFIC_CLOUD_FLUSH_SEC", DEFAULT_CLOUD_FLUSH_SEC, 5.0, 600.0)
        )
        self._enable_bg = enable_background_thread
        self._firestore_db_factory = firestore_db_factory
        self._clock_ms = clock_ms
        self._worker_id = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"

        self._buf_lock = threading.Lock()
        # key: (minute_ms, service_id, status_class) -> [count, lat_sum_ms, lat_max_ms, hist_list]
        self._product_buf: Dict[Tuple[int, str, str], List[Any]] = {}
        # key: (minute_ms, category, status_class) -> count
        self._internal_buf: Dict[Tuple[int, str, str], int] = {}
        self._first_buffered_ms: Optional[int] = None
        self._dropped_overflow: int = 0

        self._db_init_lock = threading.Lock()
        self._db_ready = False
        self._db_lock = threading.Lock()
        self._cloud_flush_lock = threading.Lock()
        self._cached_db: Any = None
        self._cached_db_id: Optional[str] = None
        self._bg_started = False
        self._stop_event = threading.Event()
        self._bg_thread: Optional[threading.Thread] = None
        self._last_cloud_flush_attempt_mono = 0.0
        self._last_cleanup_mono = 0.0
        self._last_cloud_error: Optional[str] = None
        self._last_local_error: Optional[str] = None
        self._last_cloud_flush_ms: Optional[int] = None
        self._known_cloud_tracking_started_ms: Optional[int] = None

        self._read_cache_lock = threading.Lock()
        self._remote_cache: Dict[str, Tuple[Dict[str, Any], float]] = {}

        if self._enable_bg:
            atexit.register(self.shutdown)

    @property
    def environment(self) -> TrafficEnvironment:
        return self._env

    @property
    def db_path(self) -> str:
        return self._db_path

    # ------------------------------------------------------------------
    # SQLite WAL helpers
    # ------------------------------------------------------------------

    def _connect(self, *, init_wal: bool = False) -> sqlite3.Connection:
        if init_wal:
            parent = Path(self._db_path).parent
            parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path, timeout=3.0, isolation_level=None)
        if init_wal:
            conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=3000;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA cache_size=-16000;")
        return conn

    def _ensure_schema(self) -> None:
        if self._db_ready:
            return
        with self._db_init_lock:
            if self._db_ready:
                return
            conn = self._connect(init_wal=True)
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS traffic_minute_buckets (
                        environment TEXT NOT NULL,
                        minute_ms INTEGER NOT NULL,
                        service_id TEXT NOT NULL,
                        status_class TEXT NOT NULL,
                        count INTEGER NOT NULL DEFAULT 0,
                        latency_sum_ms REAL NOT NULL DEFAULT 0.0,
                        latency_max_ms REAL NOT NULL DEFAULT 0.0,
                        hist_json TEXT NOT NULL,
                        PRIMARY KEY (environment, minute_ms, service_id, status_class)
                    );
                    CREATE INDEX IF NOT EXISTS idx_traffic_min_env_ts
                        ON traffic_minute_buckets (environment, minute_ms);

                    CREATE TABLE IF NOT EXISTS traffic_internal_minute_buckets (
                        environment TEXT NOT NULL,
                        minute_ms INTEGER NOT NULL,
                        category TEXT NOT NULL,
                        status_class TEXT NOT NULL,
                        count INTEGER NOT NULL DEFAULT 0,
                        PRIMARY KEY (environment, minute_ms, category, status_class)
                    );
                    CREATE INDEX IF NOT EXISTS idx_traffic_int_env_ts
                        ON traffic_internal_minute_buckets (environment, minute_ms);

                    CREATE TABLE IF NOT EXISTS traffic_cloud_pending (
                        environment TEXT NOT NULL,
                        minute_ms INTEGER NOT NULL,
                        service_id TEXT NOT NULL,
                        status_class TEXT NOT NULL,
                        count INTEGER NOT NULL DEFAULT 0,
                        latency_sum_ms REAL NOT NULL DEFAULT 0.0,
                        latency_max_ms REAL NOT NULL DEFAULT 0.0,
                        hist_json TEXT NOT NULL,
                        PRIMARY KEY (environment, minute_ms, service_id, status_class)
                    );

                    CREATE TABLE IF NOT EXISTS traffic_internal_cloud_pending (
                        environment TEXT NOT NULL,
                        minute_ms INTEGER NOT NULL,
                        category TEXT NOT NULL,
                        status_class TEXT NOT NULL,
                        count INTEGER NOT NULL DEFAULT 0,
                        PRIMARY KEY (environment, minute_ms, category, status_class)
                    );

                    CREATE TABLE IF NOT EXISTS traffic_meta (
                        environment TEXT PRIMARY KEY,
                        tracking_started_ms INTEGER,
                        last_flushed_ms INTEGER,
                        last_cloud_flush_ms INTEGER
                    );

                    CREATE TABLE IF NOT EXISTS traffic_lease (
                        name TEXT PRIMARY KEY,
                        owner_id TEXT NOT NULL,
                        expires_at_ms INTEGER NOT NULL
                    );
                    """
                )
                self._db_ready = True
            finally:
                conn.close()

    def _start_bg_thread_if_needed(self) -> None:
        if not self._enable_bg or self._bg_started:
            return
        with self._buf_lock:
            if self._bg_started:
                return
            self._bg_started = True
            self._stop_event.clear()
            t = threading.Thread(target=self._flush_loop, name="laterbox-traffic-flusher", daemon=True)
            self._bg_thread = t
            t.start()

    def _flush_loop(self) -> None:
        while not self._stop_event.wait(self._local_flush_sec):
            try:
                self.flush_local()
            except Exception as exc:  # pragma: no cover - defensive
                self._last_local_error = type(exc).__name__
                logger.debug("Traffic local flush failed: %s", self._last_local_error)

            now_mono = time.monotonic()
            if now_mono - self._last_cloud_flush_attempt_mono >= self._cloud_flush_sec:
                self._last_cloud_flush_attempt_mono = now_mono
                try:
                    self.flush_cloud_if_leader()
                except Exception as exc:  # pragma: no cover - defensive
                    self._last_cloud_error = type(exc).__name__
                    logger.debug("Traffic cloud flush failed: %s", self._last_cloud_error)

            if now_mono - self._last_cleanup_mono >= RETENTION_CLEANUP_INTERVAL_SEC:
                self._last_cleanup_mono = now_mono
                try:
                    self.cleanup_expired()
                except Exception as exc:  # pragma: no cover - defensive
                    logger.debug("Traffic retention cleanup failed: %s", type(exc).__name__)

    def shutdown(self) -> None:
        """Graceful shutdown flush (best-effort, never raises)."""
        try:
            self._stop_event.set()
            bg = self._bg_thread
            if bg is not None and bg.is_alive() and bg is not threading.current_thread():
                bg.join(timeout=2.0)
            self.flush_local()
            if self._use_firestore():
                self.flush_cloud_if_leader(force=True)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Hot path: record exactly one completed HTTP request (fail-open)
    # ------------------------------------------------------------------

    def record_request(
        self,
        *,
        method: str,
        path: str,
        status_code: int,
        latency_ms: float = 0.0,
        timestamp_ms: Optional[int] = None,
    ) -> None:
        try:
            classified: ClassifiedRoute = classify_request(method, path)
            status_cls = status_code_to_class(status_code)
            ts_ms = int(timestamp_ms) if timestamp_ms is not None else self._clock_ms()
            min_ms = _minute_floor_ms(ts_ms)
            safe_lat = max(0.0, min(600_000.0, float(latency_ms or 0.0)))

            with self._buf_lock:
                if self._first_buffered_ms is None or ts_ms < self._first_buffered_ms:
                    self._first_buffered_ms = ts_ms

                if classified.kind == "product":
                    key = (min_ms, classified.category_id, status_cls)
                    slot = self._product_buf.get(key)
                    if slot is None:
                        if len(self._product_buf) >= MAX_PENDING_MEMORY_KEYS:
                            self._dropped_overflow += 1
                            return
                        slot = _empty_stat_slot()
                        self._product_buf[key] = slot
                    slot[0] += 1
                    slot[1] += safe_lat
                    if safe_lat > slot[2]:
                        slot[2] = safe_lat
                    slot[3][latency_bucket_index(safe_lat)] += 1
                else:
                    ikey = (min_ms, classified.category_id, status_cls)
                    if ikey not in self._internal_buf and len(self._internal_buf) >= MAX_PENDING_MEMORY_KEYS:
                        self._dropped_overflow += 1
                        return
                    self._internal_buf[ikey] = self._internal_buf.get(ikey, 0) + 1

            self._start_bg_thread_if_needed()
        except Exception:
            # Fail open: telemetry must never interfere with API responses.
            return

    # ------------------------------------------------------------------
    # Flush Tier 1 (memory) -> Tier 2 (SQLite WAL)
    # ------------------------------------------------------------------

    def flush_local(self) -> int:
        with self._buf_lock:
            if not self._product_buf and not self._internal_buf:
                return 0
            prod_snapshot = self._product_buf
            int_snapshot = self._internal_buf
            first_ts = self._first_buffered_ms
            self._product_buf = {}
            self._internal_buf = {}
            self._first_buffered_ms = None

        now_ms = self._clock_ms()
        flushed_requests = sum(int(v[0]) for v in prod_snapshot.values()) + sum(int(v) for v in int_snapshot.values())

        try:
            use_fs = self._use_firestore()
            self._ensure_schema()
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                for (min_ms, svc_id, status_cls), slot in prod_snapshot.items():
                    cnt, lsum, lmax, hist = int(slot[0]), float(slot[1]), float(slot[2]), slot[3]
                    # 1. Local authoritative table
                    self._upsert_product_row(conn, "traffic_minute_buckets", min_ms, svc_id, status_cls, cnt, lsum, lmax, hist)
                    # 2. Cloud pending delta queue (only when Firestore is enabled)
                    if use_fs:
                        self._upsert_product_row(conn, "traffic_cloud_pending", min_ms, svc_id, status_cls, cnt, lsum, lmax, hist)

                for (min_ms, cat, status_cls), cnt in int_snapshot.items():
                    self._upsert_internal_row(conn, "traffic_internal_minute_buckets", min_ms, cat, status_cls, int(cnt))
                    if use_fs:
                        self._upsert_internal_row(conn, "traffic_internal_cloud_pending", min_ms, cat, status_cls, int(cnt))

                started_candidate = first_ts if first_ts is not None else now_ms
                conn.execute(
                    """
                    INSERT INTO traffic_meta (environment, tracking_started_ms, last_flushed_ms, last_cloud_flush_ms)
                    VALUES (?, ?, ?, NULL)
                    ON CONFLICT(environment) DO UPDATE SET
                        tracking_started_ms = CASE
                            WHEN tracking_started_ms IS NULL THEN excluded.tracking_started_ms
                            WHEN excluded.tracking_started_ms < tracking_started_ms THEN excluded.tracking_started_ms
                            ELSE tracking_started_ms
                        END,
                        last_flushed_ms = CASE
                            WHEN last_flushed_ms IS NULL THEN excluded.last_flushed_ms
                            WHEN excluded.last_flushed_ms > last_flushed_ms THEN excluded.last_flushed_ms
                            ELSE last_flushed_ms
                        END
                    """,
                    (self._env, started_candidate, now_ms),
                )
                conn.execute("COMMIT")
                self._last_local_error = None
                return flushed_requests
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
            finally:
                conn.close()
        except Exception as exc:
            self._last_local_error = type(exc).__name__
            # Put unsaved deltas back into memory (bounded) so transient lock errors don't drop data.
            with self._buf_lock:
                for k, v in prod_snapshot.items():
                    existing = self._product_buf.get(k)
                    if existing is None:
                        if len(self._product_buf) < MAX_PENDING_MEMORY_KEYS:
                            self._product_buf[k] = v
                        else:
                            self._dropped_overflow += int(v[0])
                    else:
                        _merge_stat_slot(existing, v[0], v[1], v[2], v[3])
                for k, c in int_snapshot.items():
                    if k in self._internal_buf or len(self._internal_buf) < MAX_PENDING_MEMORY_KEYS:
                        self._internal_buf[k] = self._internal_buf.get(k, 0) + c
                    else:
                        self._dropped_overflow += int(c)
                if first_ts is not None and (self._first_buffered_ms is None or first_ts < self._first_buffered_ms):
                    self._first_buffered_ms = first_ts
            return 0

    def _upsert_product_row(
        self,
        conn: sqlite3.Connection,
        table: str,
        min_ms: int,
        svc_id: str,
        status_cls: str,
        cnt: int,
        lsum: float,
        lmax: float,
        hist: List[int],
    ) -> None:
        row = conn.execute(
            f"SELECT count, latency_sum_ms, latency_max_ms, hist_json FROM {table} "
            "WHERE environment=? AND minute_ms=? AND service_id=? AND status_class=?",
            (self._env, min_ms, svc_id, status_cls),
        ).fetchone()
        if row is None:
            conn.execute(
                f"INSERT INTO {table} (environment, minute_ms, service_id, status_class, count, latency_sum_ms, latency_max_ms, hist_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (self._env, min_ms, svc_id, status_cls, cnt, lsum, lmax, json.dumps(hist)),
            )
        else:
            prev_cnt, prev_sum, prev_max, prev_hist_raw = row
            merged_hist = _decode_hist(prev_hist_raw)
            merge_histograms(merged_hist, hist)
            conn.execute(
                f"UPDATE {table} SET count=?, latency_sum_ms=?, latency_max_ms=?, hist_json=? "
                "WHERE environment=? AND minute_ms=? AND service_id=? AND status_class=?",
                (
                    int(prev_cnt) + cnt,
                    float(prev_sum) + lsum,
                    max(float(prev_max), lmax),
                    json.dumps(merged_hist),
                    self._env,
                    min_ms,
                    svc_id,
                    status_cls,
                ),
            )

    def _upsert_internal_row(
        self,
        conn: sqlite3.Connection,
        table: str,
        min_ms: int,
        cat: str,
        status_cls: str,
        cnt: int,
    ) -> None:
        conn.execute(
            f"""
            INSERT INTO {table} (environment, minute_ms, category, status_class, count)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(environment, minute_ms, category, status_class) DO UPDATE SET
                count = count + excluded.count
            """,
            (self._env, min_ms, cat, status_cls, cnt),
        )

    # ------------------------------------------------------------------
    # Flush Tier 2 (SQLite pending queue) -> Tier 3 (Firestore durable rollups)
    # ------------------------------------------------------------------

    @staticmethod
    def _fs_get_with_timeout(ref: Any, timeout: float = 10.0) -> Any:
        try:
            return ref.get(timeout=timeout)
        except TypeError:
            return ref.get()

    @staticmethod
    def _fs_get_all_with_timeout(db: Any, refs: List[Any], timeout: float = 10.0) -> List[Any]:
        try:
            return list(db.get_all(refs, timeout=timeout))
        except TypeError:
            return list(db.get_all(refs))

    @staticmethod
    def _fs_commit_with_timeout(batch: Any, timeout: float = 10.0) -> Any:
        try:
            return batch.commit(timeout=timeout)
        except TypeError:
            return batch.commit()

    @staticmethod
    def _is_timeout_error(exc: Exception) -> bool:
        name = type(exc).__name__
        return (
            isinstance(exc, TimeoutError)
            or name in ("ReadTimeout", "ConnectTimeout", "Timeout", "DeadlineExceeded", "GatewayTimeout")
            or "timed out" in str(exc).lower()
        )

    def _reset_firestore_db(self) -> None:
        with self._db_lock:
            self._cached_db = None
            self._cached_db_id = None

    def _get_firestore_db(self) -> Any:
        if self._firestore_db_factory is not None:
            return self._firestore_db_factory()
        if not _has_firestore_creds():
            return None
        fb_fs = _get_fb_firestore()
        if fb_fs is None:
            return None
        database_id = os.environ.get("LATERBOX_FIRESTORE_DATABASE_ID", "").strip()
        with self._db_lock:
            if self._cached_db is not None and self._cached_db_id == database_id:
                return self._cached_db
            from config.auth import get_firebase_app
            from config.repository import FirestoreConfigRepository

            app = get_firebase_app()
            if app is None:
                return None
            if database_id and database_id != "(default)":
                client = fb_fs.client(app=app, database_id=database_id)
            else:
                client = fb_fs.client(app=app)
            client = FirestoreConfigRepository._configure_rest_transport(client)
            self._cached_db = client
            self._cached_db_id = database_id
            return client

    def _use_firestore(self) -> bool:
        if self._firestore_db_factory is not None:
            return True
        cloud_sync_env = os.environ.get("LATERBOX_TRAFFIC_CLOUD_SYNC", "").strip().lower()
        if cloud_sync_env in ("0", "false", "no", "off"):
            return False
        from storage.sqlite_firestore import is_sqlite_backend_enabled

        if is_sqlite_backend_enabled() and cloud_sync_env not in ("1", "true", "yes", "on"):
            return False
        return _has_firestore_creds() and _get_fb_firestore() is not None

    def _try_acquire_cloud_lease(self, conn: sqlite3.Connection, now_ms: int) -> bool:
        lease_name = f"cloud_flush:{self._env}"
        expires = now_ms + CLOUD_LEASE_TTL_MS
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                "SELECT owner_id, expires_at_ms FROM traffic_lease WHERE name=?",
                (lease_name,),
            ).fetchone()
            if row is None or int(row[1]) <= now_ms or row[0] == self._worker_id:
                conn.execute(
                    """
                    INSERT INTO traffic_lease (name, owner_id, expires_at_ms)
                    VALUES (?, ?, ?)
                    ON CONFLICT(name) DO UPDATE SET owner_id=excluded.owner_id, expires_at_ms=excluded.expires_at_ms
                    """,
                    (lease_name, self._worker_id, expires),
                )
                conn.execute("COMMIT")
                return True
            conn.execute("COMMIT")
            return False
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            return False

    def _release_cloud_lease(self) -> None:
        lease_name = f"cloud_flush:{self._env}"
        try:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE traffic_lease SET expires_at_ms=0 WHERE name=? AND owner_id=?",
                    (lease_name, self._worker_id),
                )
            finally:
                conn.close()
        except Exception:
            pass

    def flush_cloud_if_leader(self, *, force: bool = False) -> bool:
        if not self._use_firestore():
            return False
        acquired_local = self._cloud_flush_lock.acquire(blocking=force)
        if not acquired_local:
            return False
        try:
            return self._flush_cloud_if_leader_locked(force=force)
        finally:
            self._cloud_flush_lock.release()

    def _flush_cloud_if_leader_locked(self, *, force: bool = False) -> bool:
        from firestore_telemetry import get_firestore_quota_retry_after, is_firestore_quota_error, record_firestore_op, trip_firestore_quota_breaker

        if get_firestore_quota_retry_after(record_short_circuit=False) > 0:
            self._last_cloud_error = "quota_breaker_open"
            return False

        self._ensure_schema()
        now_ms = self._clock_ms()
        lease_acquired = False
        prod_rows: List[Any] = []
        int_rows: List[Any] = []
        conn = self._connect()
        try:
            if force:
                deadline_mono = time.monotonic() + 2.0
                while True:
                    now_ms = self._clock_ms()
                    lease_acquired = self._try_acquire_cloud_lease(conn, now_ms)
                    if lease_acquired or time.monotonic() >= deadline_mono:
                        break
                    time.sleep(0.05)
                if not lease_acquired:
                    return False
            else:
                lease_acquired = self._try_acquire_cloud_lease(conn, now_ms)
                if not lease_acquired:
                    return False

            prod_rows = conn.execute(
                "SELECT minute_ms, service_id, status_class, count, latency_sum_ms, latency_max_ms, hist_json "
                "FROM traffic_cloud_pending WHERE environment=? LIMIT 2000",
                (self._env,),
            ).fetchall()
            int_rows = conn.execute(
                "SELECT minute_ms, category, status_class, count "
                "FROM traffic_internal_cloud_pending WHERE environment=? LIMIT 2000",
                (self._env,),
            ).fetchall()
            if not prod_rows and not int_rows:
                return False

            meta_row = conn.execute(
                "SELECT tracking_started_ms FROM traffic_meta WHERE environment=?",
                (self._env,),
            ).fetchone()
            tracking_started_ms = int(meta_row[0]) if meta_row and meta_row[0] else now_ms
        finally:
            conn.close()
            if not prod_rows and not int_rows and lease_acquired:
                self._release_cloud_lease()
                lease_acquired = False

        try:
            db = self._get_firestore_db()
            if db is None:
                return False

            fb_fs = _get_fb_firestore()
            inc_cls = getattr(fb_fs, "Increment", None) if fb_fs is not None else None
            max_cls = getattr(fb_fs, "Maximum", None) if fb_fs is not None else None

            def _inc(val: Any) -> Any:
                return inc_cls(val) if inc_cls is not None else val

            prefix = _firestore_prefix()
            hours_col = db.collection(f"{prefix}_hours")
            days_col = db.collection(f"{prefix}_days")
            meta_ref = db.collection(f"{prefix}_meta").document(self._env)

            # Preserve earliest trackingStartedAtMs across disk resets without reading meta every minute.
            if self._known_cloud_tracking_started_ms is None:
                try:
                    existing_meta_snap = self._fs_get_with_timeout(meta_ref)
                    if getattr(existing_meta_snap, "exists", False):
                        em = existing_meta_snap.to_dict() or {}
                        em_start = int(em.get("trackingStartedAtMs") or 0)
                        if em_start > 0:
                            self._known_cloud_tracking_started_ms = em_start
                except Exception:
                    pass
            if self._known_cloud_tracking_started_ms is not None and self._known_cloud_tracking_started_ms > 0:
                tracking_started_ms = min(tracking_started_ms, self._known_cloud_tracking_started_ms)
            self._known_cloud_tracking_started_ms = tracking_started_ms

            hour_payloads: Dict[str, Dict[str, Any]] = {}
            day_payloads: Dict[str, Dict[str, Any]] = {}

            def _ensure_hour_doc(doc_id: str, min_ms: int) -> Dict[str, Any]:
                d = hour_payloads.get(doc_id)
                if d is None:
                    expire_dt = datetime.fromtimestamp(min_ms / 1000.0, tz=timezone.utc) + timedelta(days=FIRESTORE_TTL_DAYS)
                    hour_floor = (min_ms // 3_600_000) * 3_600_000
                    d = {
                        "env": self._env,
                        "hourStartMs": hour_floor,
                        "expireAt": expire_dt,
                        "m": {},
                        "mi": {},
                    }
                    hour_payloads[doc_id] = d
                return d

            def _ensure_day_doc(doc_id: str, min_ms: int) -> Dict[str, Any]:
                d = day_payloads.get(doc_id)
                if d is None:
                    expire_dt = datetime.fromtimestamp(min_ms / 1000.0, tz=timezone.utc) + timedelta(days=FIRESTORE_TTL_DAYS)
                    dt = datetime.fromtimestamp(min_ms / 1000.0, tz=timezone.utc)
                    day_floor = int(datetime(dt.year, dt.month, dt.day, tzinfo=timezone.utc).timestamp() * 1000)
                    d = {
                        "env": self._env,
                        "dayStartMs": day_floor,
                        "expireAt": expire_dt,
                        "h": {},
                        "hi": {},
                    }
                    day_payloads[doc_id] = d
                return d

            # Accumulate plain numeric deltas FIRST so we never depend on private Increment/Maximum attrs.
            hour_prod_agg: Dict[str, Dict[str, Dict[str, Dict[str, List[Any]]]]] = {}
            hour_int_agg: Dict[str, Dict[str, Dict[str, Dict[str, int]]]] = {}
            hour_meta_ms: Dict[str, int] = {}

            day_prod_agg: Dict[str, Dict[str, Dict[str, Dict[str, List[Any]]]]] = {}
            day_int_agg: Dict[str, Dict[str, Dict[str, Dict[str, int]]]] = {}
            day_meta_ms: Dict[str, int] = {}

            for min_ms, svc_id, status_cls, cnt, lsum, lmax, hist_raw in prod_rows:
                cnt_i = int(cnt or 0)
                if cnt_i <= 0:
                    continue
                lsum_f = float(lsum or 0.0)
                lmax_f = float(lmax or 0.0)
                hist = _decode_hist(hist_raw)
                dt = datetime.fromtimestamp(min_ms / 1000.0, tz=timezone.utc)
                m_key = str(dt.minute)
                hr_key = str(dt.hour)

                h_id = _hour_doc_id(self._env, min_ms)
                hour_meta_ms.setdefault(h_id, min_ms)
                h_slot = hour_prod_agg.setdefault(h_id, {}).setdefault(m_key, {}).setdefault(svc_id, {}).get(status_cls)
                if h_slot is None:
                    h_slot = _empty_stat_slot()
                    hour_prod_agg[h_id][m_key][svc_id][status_cls] = h_slot
                _merge_stat_slot(h_slot, cnt_i, lsum_f, lmax_f, hist)

                d_id = _day_doc_id(self._env, min_ms)
                day_meta_ms.setdefault(d_id, min_ms)
                d_slot = day_prod_agg.setdefault(d_id, {}).setdefault(hr_key, {}).setdefault(svc_id, {}).get(status_cls)
                if d_slot is None:
                    d_slot = _empty_stat_slot()
                    day_prod_agg[d_id][hr_key][svc_id][status_cls] = d_slot
                _merge_stat_slot(d_slot, cnt_i, lsum_f, lmax_f, hist)

            for min_ms, cat, status_cls, cnt in int_rows:
                cnt_i = int(cnt or 0)
                if cnt_i <= 0:
                    continue
                dt = datetime.fromtimestamp(min_ms / 1000.0, tz=timezone.utc)
                m_key = str(dt.minute)
                hr_key = str(dt.hour)

                h_id = _hour_doc_id(self._env, min_ms)
                hour_meta_ms.setdefault(h_id, min_ms)
                hi = hour_int_agg.setdefault(h_id, {}).setdefault(m_key, {}).setdefault(cat, {})
                hi[status_cls] = hi.get(status_cls, 0) + cnt_i

                d_id = _day_doc_id(self._env, min_ms)
                day_meta_ms.setdefault(d_id, min_ms)
                di = day_int_agg.setdefault(d_id, {}).setdefault(hr_key, {}).setdefault(cat, {})
                di[status_cls] = di.get(status_cls, 0) + cnt_i

            def _wrap_stat_slot(slot: List[Any]) -> Dict[str, Any]:
                cnt_v = int(slot[0])
                lsum_v = round(float(slot[1]), 2)
                lmax_v = round(float(slot[2]), 2)
                h_map = {str(i): _inc(int(v)) for i, v in enumerate(slot[3]) if int(v) > 0}
                out: Dict[str, Any] = {
                    "c": _inc(cnt_v),
                    "ls": _inc(lsum_v),
                }
                if max_cls is not None:
                    out["lm"] = max_cls(lmax_v)
                if h_map:
                    out["h"] = h_map
                return out

            for doc_id, ref_min_ms in hour_meta_ms.items():
                hdoc = _ensure_hour_doc(doc_id, ref_min_ms)
                for m_key, svcs in hour_prod_agg.get(doc_id, {}).items():
                    for svc_id, statuses in svcs.items():
                        for status_cls, slot in statuses.items():
                            hdoc["m"].setdefault(m_key, {}).setdefault(svc_id, {})[status_cls] = _wrap_stat_slot(slot)
                for m_key, cats in hour_int_agg.get(doc_id, {}).items():
                    for cat, statuses in cats.items():
                        for status_cls, cnt_v in statuses.items():
                            hdoc["mi"].setdefault(m_key, {}).setdefault(cat, {})[status_cls] = _inc(cnt_v)

            for doc_id, ref_min_ms in day_meta_ms.items():
                ddoc = _ensure_day_doc(doc_id, ref_min_ms)
                for hr_key, svcs in day_prod_agg.get(doc_id, {}).items():
                    for svc_id, statuses in svcs.items():
                        for status_cls, slot in statuses.items():
                            ddoc["h"].setdefault(hr_key, {}).setdefault(svc_id, {})[status_cls] = _wrap_stat_slot(slot)
                for hr_key, cats in day_int_agg.get(doc_id, {}).items():
                    for cat, statuses in cats.items():
                        for status_cls, cnt_v in statuses.items():
                            ddoc["hi"].setdefault(hr_key, {}).setdefault(cat, {})[status_cls] = _inc(cnt_v)

            pending_writes: List[Tuple[Any, Dict[str, Any]]] = []
            for doc_id, payload in hour_payloads.items():
                if not payload["m"]:
                    payload.pop("m")
                if not payload["mi"]:
                    payload.pop("mi")
                pending_writes.append((hours_col.document(doc_id), payload))
            for doc_id, payload in day_payloads.items():
                if not payload["h"]:
                    payload.pop("h")
                if not payload["hi"]:
                    payload.pop("hi")
                pending_writes.append((days_col.document(doc_id), payload))
            pending_writes.append((
                meta_ref,
                {
                    "env": self._env,
                    "schemaVersion": 1,
                    "trackingStartedAtMs": tracking_started_ms,
                    "lastFlushedAtMs": now_ms,
                },
            ))

            write_count = 0
            try:
                for start in range(0, len(pending_writes), 400):
                    chunk = pending_writes[start : start + 400]
                    batch = db.batch()
                    for ref, payload in chunk:
                        batch.set(ref, payload, merge=True)
                    self._fs_commit_with_timeout(batch)
                    write_count += len(chunk)
                record_firestore_op(
                    repository="traffic",
                    collection="traffic_rollups",
                    op_type="write",
                    count=write_count,
                )
            except Exception as exc:
                self._last_cloud_error = type(exc).__name__
                if is_firestore_quota_error(exc):
                    self._reset_firestore_db()
                    trip_firestore_quota_breaker(repository="traffic", collection="traffic_rollups")
                elif self._is_timeout_error(exc):
                    self._reset_firestore_db()
                return False

            # Strictly subtract ONLY the exact deltas we committed so concurrent flushes are preserved.
            conn2 = self._connect()
            try:
                conn2.execute("BEGIN IMMEDIATE")
                for min_ms, svc_id, status_cls, cnt, lsum, _lmax, hist_raw in prod_rows:
                    cur = conn2.execute(
                        "SELECT count, latency_sum_ms, latency_max_ms, hist_json FROM traffic_cloud_pending "
                        "WHERE environment=? AND minute_ms=? AND service_id=? AND status_class=?",
                        (self._env, min_ms, svc_id, status_cls),
                    ).fetchone()
                    if cur is None:
                        continue
                    rem_cnt = int(cur[0]) - int(cnt or 0)
                    if rem_cnt <= 0:
                        conn2.execute(
                            "DELETE FROM traffic_cloud_pending "
                            "WHERE environment=? AND minute_ms=? AND service_id=? AND status_class=?",
                            (self._env, min_ms, svc_id, status_cls),
                        )
                    else:
                        rem_sum = max(0.0, float(cur[1]) - float(lsum or 0.0))
                        cur_hist = _decode_hist(cur[3])
                        flushed_hist = _decode_hist(hist_raw)
                        for i in range(len(cur_hist)):
                            cur_hist[i] = max(0, cur_hist[i] - flushed_hist[i])
                        conn2.execute(
                            "UPDATE traffic_cloud_pending SET count=?, latency_sum_ms=?, hist_json=? "
                            "WHERE environment=? AND minute_ms=? AND service_id=? AND status_class=?",
                            (rem_cnt, rem_sum, json.dumps(cur_hist), self._env, min_ms, svc_id, status_cls),
                        )
                for min_ms, cat, status_cls, cnt in int_rows:
                    cur = conn2.execute(
                        "SELECT count FROM traffic_internal_cloud_pending "
                        "WHERE environment=? AND minute_ms=? AND category=? AND status_class=?",
                        (self._env, min_ms, cat, status_cls),
                    ).fetchone()
                    if cur is None:
                        continue
                    rem_cnt = int(cur[0]) - int(cnt or 0)
                    if rem_cnt <= 0:
                        conn2.execute(
                            "DELETE FROM traffic_internal_cloud_pending "
                            "WHERE environment=? AND minute_ms=? AND category=? AND status_class=?",
                            (self._env, min_ms, cat, status_cls),
                        )
                    else:
                        conn2.execute(
                            "UPDATE traffic_internal_cloud_pending SET count=? "
                            "WHERE environment=? AND minute_ms=? AND category=? AND status_class=?",
                            (rem_cnt, self._env, min_ms, cat, status_cls),
                        )
                conn2.execute(
                    "UPDATE traffic_meta SET last_cloud_flush_ms=? WHERE environment=?",
                    (now_ms, self._env),
                )
                conn2.execute("COMMIT")
                self._last_cloud_flush_ms = now_ms
                self._last_cloud_error = None
                return True
            except Exception:
                try:
                    conn2.execute("ROLLBACK")
                except Exception:
                    pass
                return False
            finally:
                conn2.close()
        finally:
            if lease_acquired:
                self._release_cloud_lease()

    # ------------------------------------------------------------------
    # Bounded 30-day retention cleanup
    # ------------------------------------------------------------------

    def cleanup_expired(self, *, now_ms: Optional[int] = None) -> int:
        current_ms = now_ms if now_ms is not None else self._clock_ms()
        cutoff_ms = current_ms - RETENTION_DAYS * 86_400_000
        self._ensure_schema()
        conn = self._connect()
        deleted = 0
        try:
            conn.execute("BEGIN IMMEDIATE")
            for tbl in (
                "traffic_minute_buckets",
                "traffic_internal_minute_buckets",
                "traffic_cloud_pending",
                "traffic_internal_cloud_pending",
            ):
                cur = conn.execute(
                    f"DELETE FROM {tbl} WHERE minute_ms < ?",
                    (cutoff_ms,),
                )
                deleted += max(0, cur.rowcount or 0)
            conn.execute("COMMIT")
            return deleted
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            return 0
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Read path: build bounded admin overview response
    # ------------------------------------------------------------------

    def _read_sqlite_table(
        self,
        *,
        env: TrafficEnvironment,
        product_table: str,
        internal_table: str,
        start_ms: int,
        end_ms: int,
    ) -> Tuple[
        List[Tuple[int, str, str, int, float, float, List[int]]],
        List[Tuple[int, str, str, int]],
        Optional[int],
        Optional[int],
        Optional[int],
        int,
    ]:
        self._ensure_schema()
        conn = self._connect()
        try:
            prod_rows = [
                (int(r[0]), str(r[1]), str(r[2]), int(r[3]), float(r[4]), float(r[5]), _decode_hist(r[6]))
                for r in conn.execute(
                    f"SELECT minute_ms, service_id, status_class, count, latency_sum_ms, latency_max_ms, hist_json "
                    f"FROM {product_table} WHERE environment=? AND minute_ms >= ? AND minute_ms <= ?",
                    (env, start_ms, end_ms),
                ).fetchall()
            ]
            int_rows = [
                (int(r[0]), str(r[1]), str(r[2]), int(r[3]))
                for r in conn.execute(
                    f"SELECT minute_ms, category, status_class, count "
                    f"FROM {internal_table} WHERE environment=? AND minute_ms >= ? AND minute_ms <= ?",
                    (env, start_ms, end_ms),
                ).fetchall()
            ]
            meta = conn.execute(
                "SELECT tracking_started_ms, last_flushed_ms, last_cloud_flush_ms FROM traffic_meta WHERE environment=?",
                (env,),
            ).fetchone()
            pending_cnt_row = conn.execute(
                "SELECT COALESCE(SUM(count), 0) FROM traffic_cloud_pending WHERE environment=?",
                (env,),
            ).fetchone()
            pending_cnt = int(pending_cnt_row[0] or 0) if pending_cnt_row else 0
            started = int(meta[0]) if meta and meta[0] else None
            last_flushed = int(meta[1]) if meta and meta[1] else None
            last_cloud = int(meta[2]) if meta and meta[2] else None
            return prod_rows, int_rows, started, last_flushed, last_cloud, pending_cnt
        finally:
            conn.close()

    def _read_external_sqlite_table(
        self,
        *,
        db_path: str,
        env: TrafficEnvironment,
        start_ms: int,
        end_ms: int,
    ) -> Tuple[
        List[Tuple[int, str, str, int, float, float, List[int]]],
        List[Tuple[int, str, str, int]],
        Optional[int],
        Optional[int],
        Optional[int],
        int,
    ]:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
        try:
            conn.execute("PRAGMA busy_timeout=5000;")
            prod_rows = [
                (int(r[0]), str(r[1]), str(r[2]), int(r[3]), float(r[4]), float(r[5]), _decode_hist(r[6]))
                for r in conn.execute(
                    "SELECT minute_ms, service_id, status_class, count, latency_sum_ms, latency_max_ms, hist_json "
                    "FROM traffic_minute_buckets WHERE environment=? AND minute_ms >= ? AND minute_ms <= ?",
                    (env, start_ms, end_ms),
                ).fetchall()
            ]
            int_rows = [
                (int(r[0]), str(r[1]), str(r[2]), int(r[3]))
                for r in conn.execute(
                    "SELECT minute_ms, category, status_class, count "
                    "FROM traffic_internal_minute_buckets WHERE environment=? AND minute_ms >= ? AND minute_ms <= ?",
                    (env, start_ms, end_ms),
                ).fetchall()
            ]
            meta = conn.execute(
                "SELECT tracking_started_ms, last_flushed_ms, last_cloud_flush_ms FROM traffic_meta WHERE environment=?",
                (env,),
            ).fetchone()
            started = int(meta[0]) if meta and meta[0] else None
            last_flushed = int(meta[1]) if meta and meta[1] else None
            last_cloud = int(meta[2]) if meta and meta[2] else None
            return prod_rows, int_rows, started, last_flushed, last_cloud, 0
        finally:
            conn.close()

    def _read_firestore_range(
        self,
        *,
        env: TrafficEnvironment,
        range_key: TrafficRange,
        start_ms: int,
        end_ms: int,
    ) -> Tuple[
        bool,
        List[Tuple[int, str, str, int, float, float, List[int]]],
        List[Tuple[int, str, str, int]],
        Optional[int],
        Optional[int],
        List[Tuple[int, int]],
    ]:
        """Returns (ok, prod_rows, int_rows, tracking_started_ms, last_flushed_ms, recent_minute_counts)."""
        if not self._use_firestore():
            return False, [], [], None, None, []
        from firestore_telemetry import get_firestore_quota_retry_after, is_firestore_quota_error, record_firestore_op, trip_firestore_quota_breaker

        if get_firestore_quota_retry_after(record_short_circuit=False) > 0:
            self._last_cloud_error = "quota_breaker_open"
            return False, [], [], None, None, []

        prefix = _firestore_prefix()
        prod_rows: List[Tuple[int, str, str, int, float, float, List[int]]] = []
        int_rows: List[Tuple[int, str, str, int]] = []
        recent_minute_counts: List[Tuple[int, int]] = []
        tracking_started_ms: Optional[int] = None
        last_flushed_ms: Optional[int] = None

        try:
            db = self._get_firestore_db()
            if db is None:
                return False, [], [], None, None, []
            meta_ref = db.collection(f"{prefix}_meta").document(env)
            meta_snap = self._fs_get_with_timeout(meta_ref)
            record_firestore_op(repository="traffic", collection="traffic_meta", op_type="point_read", count=1)
            if getattr(meta_snap, "exists", False):
                m = meta_snap.to_dict() or {}
                if m.get("trackingStartedAtMs"):
                    tracking_started_ms = int(m["trackingStartedAtMs"])
                if m.get("lastFlushedAtMs"):
                    last_flushed_ms = int(m["lastFlushedAtMs"])

            if range_key in ("1h", "24h"):
                col = db.collection(f"{prefix}_hours")
                doc_ids: List[str] = []
                cur = (start_ms // 3_600_000) * 3_600_000
                while cur <= end_ms:
                    doc_ids.append(_hour_doc_id(env, cur))
                    cur += 3_600_000
                refs = [col.document(did) for did in doc_ids]
                if refs:
                    record_firestore_op(repository="traffic", collection="traffic_hours", op_type="batch_read", count=len(refs))
                    for snap in self._fs_get_all_with_timeout(db, refs):
                        if not getattr(snap, "exists", False):
                            continue
                        doc = snap.to_dict() or {}
                        if doc.get("env") != env:
                            continue
                        hour_start = int(doc.get("hourStartMs") or 0)
                        for m_key, svcs in (doc.get("m") or {}).items():
                            minute = _parse_int_key(m_key)
                            if minute is None or not isinstance(svcs, dict):
                                continue
                            ts = hour_start + minute * 60_000
                            if ts < start_ms or ts > end_ms:
                                continue
                            for svc_id, statuses in svcs.items():
                                if not isinstance(statuses, dict):
                                    continue
                                for sc, slot in statuses.items():
                                    if isinstance(slot, dict):
                                        cnt, lsum, lmax, hist = _extract_firestore_slot_payload(slot)
                                        if cnt > 0:
                                            prod_rows.append((ts, str(svc_id), str(sc), cnt, lsum, lmax, hist))
                        for m_key, cats in (doc.get("mi") or {}).items():
                            minute = _parse_int_key(m_key)
                            if minute is None or not isinstance(cats, dict):
                                continue
                            ts = hour_start + minute * 60_000
                            if ts < start_ms or ts > end_ms:
                                continue
                            for cat_id, statuses in cats.items():
                                if not isinstance(statuses, dict):
                                    continue
                                for sc, raw_c in statuses.items():
                                    cnt = int(raw_c or 0)
                                    if cnt > 0:
                                        int_rows.append((ts, str(cat_id), str(sc), cnt))
            else:
                col = db.collection(f"{prefix}_days")
                start_dt = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc).date()
                end_dt = datetime.fromtimestamp(end_ms / 1000.0, tz=timezone.utc).date()
                doc_ids = []
                cur_d = start_dt
                while cur_d <= end_dt:
                    doc_ids.append(f"{env}_{cur_d.strftime('%Y%m%d')}")
                    cur_d += timedelta(days=1)
                refs = [col.document(did) for did in doc_ids]
                if refs:
                    record_firestore_op(repository="traffic", collection="traffic_days", op_type="batch_read", count=len(refs))
                    for snap in self._fs_get_all_with_timeout(db, refs):
                        if not getattr(snap, "exists", False):
                            continue
                        doc = snap.to_dict() or {}
                        if doc.get("env") != env:
                            continue
                        day_start = int(doc.get("dayStartMs") or 0)
                        for hr_key, svcs in (doc.get("h") or {}).items():
                            hr = _parse_int_key(hr_key)
                            if hr is None or not isinstance(svcs, dict):
                                continue
                            ts = day_start + hr * 3_600_000
                            if ts < start_ms or ts > end_ms:
                                continue
                            for svc_id, statuses in svcs.items():
                                if not isinstance(statuses, dict):
                                    continue
                                for sc, slot in statuses.items():
                                    if isinstance(slot, dict):
                                        cnt, lsum, lmax, hist = _extract_firestore_slot_payload(slot)
                                        if cnt > 0:
                                            prod_rows.append((ts, str(svc_id), str(sc), cnt, lsum, lmax, hist))
                        for hr_key, cats in (doc.get("hi") or {}).items():
                            hr = _parse_int_key(hr_key)
                            if hr is None or not isinstance(cats, dict):
                                continue
                            ts = day_start + hr * 3_600_000
                            if ts < start_ms or ts > end_ms:
                                continue
                            for cat_id, statuses in cats.items():
                                if not isinstance(statuses, dict):
                                    continue
                                for sc, raw_c in statuses.items():
                                    cnt = int(raw_c or 0)
                                    if cnt > 0:
                                        int_rows.append((ts, str(cat_id), str(sc), cnt))
                # Also fetch the 1-2 current hour docs strictly for accurate minute-level live 1m/5m rates.
                hr_col = db.collection(f"{prefix}_hours")
                rate_min_start = _minute_floor_ms(end_ms) - 5 * 60_000
                rate_hr_ids = sorted({_hour_doc_id(env, rate_min_start), _hour_doc_id(env, end_ms)})
                rate_refs = [hr_col.document(did) for did in rate_hr_ids]
                record_firestore_op(repository="traffic", collection="traffic_hours", op_type="batch_read", count=len(rate_refs))
                for snap in self._fs_get_all_with_timeout(db, rate_refs):
                    if not getattr(snap, "exists", False):
                        continue
                    doc = snap.to_dict() or {}
                    if doc.get("env") != env:
                        continue
                    hour_start = int(doc.get("hourStartMs") or 0)
                    for m_key, svcs in (doc.get("m") or {}).items():
                        minute = _parse_int_key(m_key)
                        if minute is None or not isinstance(svcs, dict):
                            continue
                        ts = hour_start + minute * 60_000
                        if ts < rate_min_start or ts > end_ms:
                            continue
                        for statuses in svcs.values():
                            if not isinstance(statuses, dict):
                                continue
                            for slot in statuses.values():
                                if isinstance(slot, dict):
                                    cnt = int(slot.get("c", 0) or 0)
                                    if cnt > 0:
                                        recent_minute_counts.append((ts, cnt))
            return True, prod_rows, int_rows, tracking_started_ms, last_flushed_ms, recent_minute_counts
        except Exception as exc:
            self._last_cloud_error = type(exc).__name__
            if is_firestore_quota_error(exc):
                self._reset_firestore_db()
                trip_firestore_quota_breaker(repository="traffic", collection="traffic_read")
            elif self._is_timeout_error(exc):
                self._reset_firestore_db()
            return False, [], [], None, None, []

    def get_overview(
        self,
        *,
        range_key: TrafficRange = "24h",
        environment: Optional[TrafficEnvironment] = None,
        now_ms: Optional[int] = None,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        target_env: TrafficEnvironment = environment or self._env
        current_ms = now_ms if now_ms is not None else self._clock_ms()
        is_local_env = target_env == self._env

        # Light caching (15s) for remote env reads to keep polling cheap.
        cache_key = f"{target_env}:{range_key}"
        if now_ms is None and not is_local_env and not force_refresh:
            with self._read_cache_lock:
                cached = self._remote_cache.get(cache_key)
                if cached is not None and time.monotonic() < cached[1]:
                    return cached[0]

        bucket_ms, bucket_count, start_ms = _range_spec(range_key, current_ms)
        cur_min_ms = _minute_floor_ms(current_ms)
        rate_start_ms = cur_min_ms - 5 * 60_000
        query_start_ms = min(start_ms, rate_start_ms)

        all_prod: List[Tuple[int, str, str, int, float, float, List[int]]] = []
        all_int: List[Tuple[int, str, str, int]] = []
        rate_minute_counts: List[Tuple[int, int]] = []
        tracking_started_ms: Optional[int] = None
        last_updated_ms: Optional[int] = None
        last_cloud_ms: Optional[int] = None
        storage_mode = "sqlite_local"
        stale = False
        pending_count = 0

        cloud_ok, cloud_prod, cloud_int, cloud_started, cloud_flushed, cloud_rate_mins = self._read_firestore_range(
            env=target_env,
            range_key=range_key,
            start_ms=query_start_ms,
            end_ms=current_ms,
        )

        if cloud_ok:
            storage_mode = "firestore_hybrid" if is_local_env else "firestore_remote"
            all_prod.extend(cloud_prod)
            all_int.extend(cloud_int)
            if range_key in ("1h", "24h"):
                for ts_ms, _svc, _sc, cnt, _ls, _lm, _h in cloud_prod:
                    if rate_start_ms <= ts_ms <= current_ms and cnt > 0:
                        rate_minute_counts.append((ts_ms, cnt))
            else:
                rate_minute_counts.extend(cloud_rate_mins)
            tracking_started_ms = cloud_started
            last_updated_ms = cloud_flushed
            last_cloud_ms = cloud_flushed
            if is_local_env:
                # Merge unflushed SQLite deltas + current worker's in-memory buffer (disjoint from Firestore C).
                p_rows, i_rows, l_started, l_flushed, l_cloud, pending_count = self._read_sqlite_table(
                    env=target_env,
                    product_table="traffic_cloud_pending",
                    internal_table="traffic_internal_cloud_pending",
                    start_ms=query_start_ms,
                    end_ms=current_ms,
                )
                all_prod.extend(p_rows)
                all_int.extend(i_rows)
                for ts_ms, _svc, _sc, cnt, _ls, _lm, _h in p_rows:
                    if rate_start_ms <= ts_ms <= current_ms and cnt > 0:
                        rate_minute_counts.append((ts_ms, cnt))
                if l_started and (tracking_started_ms is None or l_started < tracking_started_ms):
                    tracking_started_ms = l_started
                if l_flushed and (last_updated_ms is None or l_flushed > last_updated_ms):
                    last_updated_ms = l_flushed
                if l_cloud and (last_cloud_ms is None or l_cloud > last_cloud_ms):
                    last_cloud_ms = l_cloud
        elif is_local_env:
            # Firestore unavailable or unconfigured: serve authoritative local SQLite table cleanly.
            storage_mode = "sqlite_local"
            p_rows, i_rows, l_started, l_flushed, l_cloud, pending_count = self._read_sqlite_table(
                env=target_env,
                product_table="traffic_minute_buckets",
                internal_table="traffic_internal_minute_buckets",
                start_ms=query_start_ms,
                end_ms=current_ms,
            )
            all_prod.extend(p_rows)
            all_int.extend(i_rows)
            for ts_ms, _svc, _sc, cnt, _ls, _lm, _h in p_rows:
                if rate_start_ms <= ts_ms <= current_ms and cnt > 0:
                    rate_minute_counts.append((ts_ms, cnt))
            tracking_started_ms = l_started
            last_updated_ms = l_flushed
            last_cloud_ms = l_cloud
            if self._use_firestore() and self._last_cloud_error:
                stale = True
        else:
            # Check for a sibling persistent SQLite WAL file (e.g. api-prod reading
            # staging's /var/lib/laterbox-staging/traffic-staging.db on an isolated mount).
            sibling_dir_env = os.environ.get("LATERBOX_TRAFFIC_SIBLING_DIR", "").strip()
            sibling_parent = Path(sibling_dir_env) if sibling_dir_env else Path(self._db_path).parent
            sibling_path = sibling_parent / f"traffic-{target_env}.db"
            if sibling_path.exists() and sibling_path.is_file():
                try:
                    storage_mode = "sqlite_local"
                    p_rows, i_rows, l_started, l_flushed, l_cloud, pending_count = self._read_external_sqlite_table(
                        db_path=str(sibling_path),
                        env=target_env,
                        start_ms=query_start_ms,
                        end_ms=current_ms,
                    )
                    all_prod.extend(p_rows)
                    all_int.extend(i_rows)
                    for ts_ms, _svc, _sc, cnt, _ls, _lm, _h in p_rows:
                        if rate_start_ms <= ts_ms <= current_ms and cnt > 0:
                            rate_minute_counts.append((ts_ms, cnt))
                    tracking_started_ms = l_started
                    last_updated_ms = l_flushed
                    last_cloud_ms = l_cloud
                except Exception:
                    storage_mode = "remote_unavailable"
                    stale = True
            else:
                # Remote environment requested and Firestore failed/unavailable: report honestly.
                storage_mode = "remote_unavailable"
                stale = True

        # Add calling worker's current in-memory buffer when reading the local environment.
        if is_local_env:
            with self._buf_lock:
                for (min_ms, svc_id, status_cls), slot in self._product_buf.items():
                    if query_start_ms <= min_ms <= current_ms and slot[0] > 0:
                        all_prod.append((min_ms, svc_id, status_cls, int(slot[0]), float(slot[1]), float(slot[2]), list(slot[3])))
                        if rate_start_ms <= min_ms <= current_ms:
                            rate_minute_counts.append((min_ms, int(slot[0])))
                for (min_ms, cat, status_cls), cnt in self._internal_buf.items():
                    if query_start_ms <= min_ms <= current_ms and cnt > 0:
                        all_int.append((min_ms, cat, status_cls, int(cnt)))
                if self._first_buffered_ms and (tracking_started_ms is None or self._first_buffered_ms < tracking_started_ms):
                    tracking_started_ms = self._first_buffered_ms

        # Aggregate summary, status distribution, service breakdown, and stacked trend
        total_requests = 0
        status_counts: Dict[str, int] = {sc: 0 for sc in STATUS_CLASSES}
        svc_totals: Dict[str, Dict[str, Any]] = {
            d.id: {
                "serviceId": d.id,
                "label": d.label,
                "description": d.description,
                "requests": 0,
                "successCount": 0,
                "errorCount": 0,
                "clientErrorCount": 0,
                "serverErrorCount": 0,
                "latencySumMs": 0.0,
                "latencyMaxMs": 0.0,
                "hist": empty_histogram(),
            }
            for d in SERVICE_DEFINITIONS
        }
        excluded_counts: Dict[str, int] = {k: 0 for k in EXCLUDED_CATEGORY_DEFINITIONS}

        # Pre-allocate contiguous time buckets (bounded: 60 / 288 / 168 / 720)
        trend_buckets: List[Dict[str, Any]] = []
        for idx in range(bucket_count):
            b_start = start_ms + idx * bucket_ms
            trend_buckets.append(
                {
                    "timestampIso": _iso_from_ms(b_start),
                    "total": 0,
                    "errorCount": 0,
                    "byService": {},
                }
            )

        elapsed_in_cur_min = max(0, min(59_999, current_ms - cur_min_ms))
        tail_weight = (60_000 - elapsed_in_cur_min) / 60_000.0
        weighted_1m = 0.0
        weighted_5m = 0.0
        for r_ts, r_cnt in rate_minute_counts:
            if r_ts == cur_min_ms:
                weighted_1m += r_cnt
                weighted_5m += r_cnt
            elif r_ts == cur_min_ms - 60_000:
                weighted_1m += r_cnt * tail_weight
                weighted_5m += r_cnt
            elif cur_min_ms - 4 * 60_000 <= r_ts < cur_min_ms - 60_000:
                weighted_5m += r_cnt
            elif r_ts == cur_min_ms - 5 * 60_000:
                weighted_5m += r_cnt * tail_weight
        last_1m_requests = int(round(weighted_1m))
        avg_rpm_5m = round(weighted_5m / 5.0, 2)

        for ts_ms, svc_id, status_cls, cnt, lsum, lmax, hist in all_prod:
            if cnt <= 0:
                continue
            sc = status_cls if status_cls in status_counts else "5xx"
            canonical_svc = svc_id if svc_id in SERVICE_DEF_BY_ID else "other_unclassified"

            if ts_ms < start_ms or ts_ms >= start_ms + bucket_count * bucket_ms:
                continue

            total_requests += cnt
            status_counts[sc] += cnt

            st = svc_totals[canonical_svc]
            st["requests"] += cnt
            if sc in ("2xx", "3xx"):
                st["successCount"] += cnt
            elif sc == "4xx":
                st["errorCount"] += cnt
                st["clientErrorCount"] += cnt
            else:
                st["errorCount"] += cnt
                st["serverErrorCount"] += cnt
            st["latencySumMs"] += lsum
            if lmax > st["latencyMaxMs"]:
                st["latencyMaxMs"] = lmax
            merge_histograms(st["hist"], hist)

            b_idx = (ts_ms - start_ms) // bucket_ms
            if 0 <= b_idx < bucket_count:
                bucket = trend_buckets[b_idx]
                bucket["total"] += cnt
                if sc in ("4xx", "5xx"):
                    bucket["errorCount"] += cnt
                bucket["byService"][canonical_svc] = bucket["byService"].get(canonical_svc, 0) + cnt

        excluded_total = 0
        for ts_ms, cat_id, _status_cls, cnt in all_int:
            if cnt <= 0 or ts_ms < start_ms or ts_ms >= start_ms + bucket_count * bucket_ms:
                continue
            key = cat_id if cat_id in excluded_counts else "docs_preflight"
            excluded_counts[key] += cnt
            excluded_total += cnt

        success_requests = status_counts["2xx"] + status_counts["3xx"]
        error_4xx = status_counts["4xx"]
        error_5xx = status_counts["5xx"]
        total_errors = error_4xx + error_5xx
        error_rate_pct = round((total_errors / total_requests) * 100.0, 2) if total_requests > 0 else 0.0
        success_rate_pct = round((success_requests / total_requests) * 100.0, 2) if total_requests > 0 else 0.0
        server_error_rate_pct = round((error_5xx / total_requests) * 100.0, 2) if total_requests > 0 else 0.0
        client_error_rate_pct = round((error_4xx / total_requests) * 100.0, 2) if total_requests > 0 else 0.0

        unclassified = svc_totals["other_unclassified"]
        unclassified_requests = unclassified["requests"]
        unclassified_error_requests = unclassified["errorCount"]
        known_service_requests = max(0, total_requests - unclassified_requests)
        known_service_client_errors = max(0, error_4xx - unclassified["clientErrorCount"])
        known_service_server_errors = max(0, error_5xx - unclassified["serverErrorCount"])
        known_service_errors = max(0, total_errors - unclassified_error_requests)
        known_service_error_rate_pct = (
            round((known_service_errors / known_service_requests) * 100.0, 2)
            if known_service_requests > 0
            else 0.0
        )
        known_service_server_error_rate_pct = (
            round((known_service_server_errors / known_service_requests) * 100.0, 2)
            if known_service_requests > 0
            else 0.0
        )

        services_out: List[Dict[str, Any]] = []
        for entry in svc_totals.values():
            reqs = entry["requests"]
            share_pct = round((reqs / total_requests) * 100.0, 1) if total_requests > 0 else 0.0
            svc_err_pct = round((entry["errorCount"] / reqs) * 100.0, 2) if reqs > 0 else 0.0
            avg_lat = round(entry["latencySumMs"] / reqs, 1) if reqs > 0 else None
            p95_lat = estimate_histogram_p95_ms(entry["hist"]) if reqs > 0 else None
            services_out.append(
                {
                    "serviceId": entry["serviceId"],
                    "label": entry["label"],
                    "description": entry["description"],
                    "requests": reqs,
                    "sharePercent": share_pct,
                    "successCount": entry["successCount"],
                    "errorCount": entry["errorCount"],
                    "clientErrorCount": entry["clientErrorCount"],
                    "serverErrorCount": entry["serverErrorCount"],
                    "errorRatePercent": svc_err_pct,
                    "avgLatencyMs": avg_lat,
                    "p95LatencyMs": p95_lat,
                    "p95IsApproximate": p95_lat is not None,
                }
            )
        services_out.sort(key=lambda s: (-s["requests"], SERVICE_DEF_BY_ID[s["serviceId"]].sort_order))

        internal_breakdown = [
            {
                "categoryId": cid,
                "label": label,
                "requests": excluded_counts[cid],
            }
            for cid, label in EXCLUDED_CATEGORY_DEFINITIONS.items()
        ]

        data_available = bool(
            (tracking_started_ms is not None and tracking_started_ms > 0)
            or total_requests > 0
            or excluded_total > 0
        )

        # Mark stale ONLY when Firestore cloud sync is lagging/broken (not in local-only sqlite_local mode).
        if (
            is_local_env
            and storage_mode == "firestore_hybrid"
            and pending_count > 0
            and last_cloud_ms is not None
            and (current_ms - last_cloud_ms) > STALE_THRESHOLD_MS
        ):
            stale = True

        # Indicate partial history when selected window starts before instrumentation began.
        has_pre_tracking_gap = bool(tracking_started_ms is not None and start_ms < tracking_started_ms)
        reported_last_updated = (
            _iso_from_ms(last_updated_ms)
            if storage_mode == "remote_unavailable"
            else (_iso_from_ms(last_updated_ms) or _iso_from_ms(current_ms))
        )

        response = {
            "generatedAt": _iso_from_ms(current_ms),
            "lastUpdatedAt": reported_last_updated,
            "environment": target_env,
            "localEnvironment": self._env,
            "range": range_key,
            "bucketSeconds": bucket_ms // 1000,
            "windowStartAt": _iso_from_ms(start_ms),
            "windowEndAt": _iso_from_ms(current_ms),
            "trackingStartedAt": _iso_from_ms(tracking_started_ms),
            "hasPreTrackingGap": has_pre_tracking_gap,
            "isStale": stale,
            "dataAvailable": data_available,
            "storageMode": storage_mode,
            "retentionDays": RETENTION_DAYS,
            "summary": {
                "totalRequests": total_requests,
                "requestsLastMinute": last_1m_requests,
                "avgRequestsPerMinute5m": avg_rpm_5m,
                "successfulRequests": success_requests,
                "successRatePercent": success_rate_pct,
                "clientErrorRequests": error_4xx,
                "serverErrorRequests": error_5xx,
                "errorRequests": total_errors,
                "errorRatePercent": error_rate_pct,
                "serverErrorRatePercent": server_error_rate_pct,
                "clientErrorRatePercent": client_error_rate_pct,
                "unclassifiedRequests": unclassified_requests,
                "unclassifiedErrorRequests": unclassified_error_requests,
                "knownServiceRequests": known_service_requests,
                "knownServiceClientErrorRequests": known_service_client_errors,
                "knownServiceServerErrorRequests": known_service_server_errors,
                "knownServiceErrorRequests": known_service_errors,
                "knownServiceErrorRatePercent": known_service_error_rate_pct,
                "knownServiceServerErrorRatePercent": known_service_server_error_rate_pct,
                "excludedInternalRequests": excluded_total,
            },
            "statusBreakdown": status_counts,
            "services": services_out,
            "excludedBreakdown": internal_breakdown,
            "trend": trend_buckets,
            "coverageNote": COVERAGE_EXPLANATION,
            "downloadsNote": (
                "Laterbox movie and episode downloads stream directly from upstream CDN URLs on-device "
                "and bypass the Laterbox API. "
                "Only stream URL resolution (/api/stream/*) reaches the backend."
            ),
            "diagnostics": {
                "pendingCloudCount": pending_count if is_local_env else 0,
                "droppedMemoryOverflow": self._dropped_overflow if is_local_env else 0,
                "lastCloudError": self._last_cloud_error if is_local_env else None,
                "lastLocalError": self._last_local_error if is_local_env else None,
            },
        }

        if now_ms is None and not is_local_env and cloud_ok:
            with self._read_cache_lock:
                self._remote_cache[cache_key] = (response, time.monotonic() + REMOTE_READ_CACHE_TTL_SEC)
        return response


_store_lock = threading.Lock()
_traffic_store: Optional[TrafficStore] = None


def get_traffic_store() -> TrafficStore:
    global _traffic_store
    if _traffic_store is not None:
        return _traffic_store
    with _store_lock:
        if _traffic_store is None:
            _traffic_store = TrafficStore()
        return _traffic_store


def set_traffic_store_for_testing(store: Optional[TrafficStore]) -> None:
    global _traffic_store
    with _store_lock:
        _traffic_store = store


def record_http_request(
    *,
    method: str,
    path: str,
    status_code: int,
    latency_ms: float = 0.0,
    timestamp_ms: Optional[int] = None,
) -> None:
    """Module-level fail-open helper invoked from _LaterboxRequestMiddleware."""
    try:
        get_traffic_store().record_request(
            method=method,
            path=path,
            status_code=status_code,
            latency_ms=latency_ms,
            timestamp_ms=timestamp_ms,
        )
    except Exception:
        return
