"""Count actual outbound attempts, including retries. No prompts, headers or raw UIDs."""
from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
import time
from contextvars import ContextVar
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from traffic.classifier import resolve_deployment_environment

request_state: ContextVar[dict | None] = ContextVar("gateway_request_state", default=None)
log = logging.getLogger("uvicorn.error.gateway")
# Laterbox EI free-tier RPM and RPD observed in AI Studio. Local estimates only:
# the provider also counts other deployments and resets daily limits at Pacific midnight.
LIMITS = {
    "gemini-4-hydrogen": (5, 20),
    "gemini-3.8-flash": (5, 20),
    "gemini-3.6-flash": (5, 20),
    "gemini-3-flash-preview": (5, 20),
    "gemini-3.5-flash-lite": (15, 500),
    "gemini-3.5-transcribe": (3, 25),
    "gemini-embedding-001": (100, 1000),
    "gemini-decision-1": (200, 10000),
    "gemini-3.8-flash-lite-tts": (3, 10),
    "gemini-3.1-flash-tts-preview": (3, 10),
}
THRESHOLDS = (70, 85, 95)


def actor_id() -> str:
    state = request_state.get()
    if state is None:
        return "system"
    for field in ("account_uid", "guest_uid", "auth_uid"):
        if state.get(field):
            return hashlib.sha256(f"{field}:{state[field]}".encode()).hexdigest()[:24]
    return "unattributed"


class UsageLedger:
    def __init__(self, path=":memory:", *, staging=False):
        self.staging = staging
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=5)
        if path != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA busy_timeout=5000")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS attempts (
                day TEXT, at REAL, model TEXT, feature TEXT, actor TEXT
            );
            CREATE INDEX IF NOT EXISTS attempts_model ON attempts(model, day, at);
            CREATE INDEX IF NOT EXISTS attempts_model_at ON attempts(model, at);
            CREATE INDEX IF NOT EXISTS attempts_day ON attempts(day);
        """)
        self.last_cleanup = ""

    @staticmethod
    def deployed():
        from storage.sqlite_firestore import is_sqlite_backend_enabled, resolve_default_sqlite_db_path
        path = resolve_default_sqlite_db_path() + ".model-usage" if is_sqlite_backend_enabled() else ":memory:"
        return UsageLedger(path, staging=resolve_deployment_environment() == "staging")

    def admit(self, model: str, feature: str, *, background: bool) -> bool:
        now = time.time()
        today = datetime.fromtimestamp(now, ZoneInfo("America/Los_Angeles")).date()
        day = today.isoformat()
        bucket = "gemini-3.5-flash-lite" if model == "gemini-flash-lite-latest" else model
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.last_cleanup != day:
                self.db.execute("DELETE FROM attempts WHERE day < ?", ((today - timedelta(days=29)).isoformat(),))
                self.last_cleanup = day
            if bucket in LIMITS:
                rpm, rpd = LIMITS[bucket]
                daily = self.db.execute("SELECT COUNT(*) FROM attempts WHERE model=? AND day=?", (bucket, day)).fetchone()[0]
                minute = self.db.execute("SELECT COUNT(*) FROM attempts WHERE model=? AND at>?", (bucket, now-60)).fetchone()[0]
                # Shared project: leave at least 20% for interactive traffic, even
                # when both environments are running scheduled enrichment.
                share = 10 if self.staging else 70
                stage_rpm = max(1, rpm // 10)
                minute_cap = stage_rpm if self.staging else max(1, rpm * 80 // 100 - stage_rpm)
                if background and (daily >= rpd * share // 100 or minute >= minute_cap):
                    return False
                for threshold in THRESHOLDS:
                    if daily * 100 < rpd * threshold <= (daily + 1) * 100:
                        log.warning("model_quota_alert model=%s threshold=%s attempts=%s limit=%s day=%s",
                                    bucket, threshold, daily + 1, rpd, day)
            self.db.execute("INSERT INTO attempts VALUES (?,?,?,?,?)", (day, now, bucket, feature, actor_id()))
            return True

    def breakdown(self, limit: int, offset: int) -> list[dict]:
        cutoff = (datetime.now(ZoneInfo("America/Los_Angeles")).date() - timedelta(days=29)).isoformat()
        with self.lock:
            rows = self.db.execute(
                """SELECT day, actor, feature, model, COUNT(*) FROM attempts WHERE day >= ?
                   GROUP BY day, actor, feature, model ORDER BY day DESC, actor, feature, model
                   LIMIT ? OFFSET ?""", (cutoff, limit, offset)
            ).fetchall()
        return [dict(day=d, actor=a, feature=f, model=m, attempts=n) for d, a, f, m, n in rows]

    def summary(self):
        day = datetime.now(ZoneInfo("America/Los_Angeles")).date().isoformat()
        with self.lock:
            rows = self.db.execute(
                "SELECT model, COUNT(*), COUNT(DISTINCT actor) FROM attempts WHERE day=? GROUP BY model", (day,)
            ).fetchall()
        return {model: {"attempts": count, "actorBuckets": actors, "dailyLimit": LIMITS.get(model, (0, None))[1],
                        "thresholdsReached": [t for t in THRESHOLDS if model in LIMITS and count * 100 >= t * LIMITS[model][1]]}
                for model, count, actors in rows}
