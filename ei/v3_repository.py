"""Firestore + in-memory repository for Experience Intelligence 3.0.

Preserves strict Firestore read/write quota discipline:
- Single compact per-user state doc (`{prefix}_ei_v3_users/{scopeDoc}`) for consent, profile, dirty flags, and refresh lease.
- Persisted recommendation snapshot (`.../meta/snapshot`) and aggregate metrics (`.../meta/metrics`).
- Batched idempotent writes via `db.get_all` + `db.batch()` for events and feedback.
- Sharded catalog index (`{prefix}_ei_v3_catalog/shard_XX`) with bounded instance-local caching.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ei.repository import (
    EiPersistenceError,
    _get_fb_firestore,
    _requires_persistent_storage,
    _safe_doc_id,
    _utc_now_ms,
    get_ei_repository,
)
from ei.v3_models import (
    AccountDataDeletionStatusV3,
    CatalogIndexStatsV3,
    CatalogRecordV3,
    CatalogShardV3,
    ConsentStateV3,
    ConsentUpdateRequestV3,
    EiV3Event,
    EvaluationMetricsV3,
    FeedbackEventV3,
    HomepageCompositionV3,
    RejectedEventV3,
    UserUnderstandingProfileV3,
)

logger = logging.getLogger("laterbox_ei.v3_repository")

CATALOG_SHARD_COUNT = 8
MAX_IN_MEMORY_USER_ENTRIES = 256
USER_STATE_CACHE_TTL_SEC = 15.0
CATALOG_CACHE_TTL_SEC = 300.0
MAX_EVENTS_PER_USER = 400
MAX_FEEDBACK_PER_USER = 400


def _shard_id_for_media_key(media_key: str) -> str:
    digest = hashlib.sha256((media_key or "").strip().encode("utf-8")).hexdigest()
    idx = int(digest[:8], 16) % CATALOG_SHARD_COUNT
    return f"shard_{idx:02d}"


class EiV3Repository:
    """Thread-safe EI 3.0 repository with Firestore REST/SDK support and deterministic in-memory fallback."""

    def __init__(self, *, prefix: Optional[str] = None, db_override: Any = None) -> None:
        self._lock = threading.RLock()
        self._prefix = (
            prefix
            or os.environ.get("LATERBOX_FIRESTORE_COLLECTION_PREFIX", "laterbox").strip()
            or "laterbox"
        )
        self._db_override = db_override

        # In-memory state (used directly in tests/offline dev and as bounded cache mirror)
        self._consent_by_scope: Dict[str, ConsentStateV3] = {}
        self._profiles_by_scope: Dict[str, UserUnderstandingProfileV3] = {}
        self._snapshots_by_scope: Dict[str, HomepageCompositionV3] = {}
        self._leases_by_scope: Dict[str, Dict[str, Any]] = {}
        self._events_by_scope: Dict[str, Dict[str, EiV3Event]] = {}
        self._feedback_by_scope: Dict[str, Dict[str, FeedbackEventV3]] = {}
        self._metrics_by_scope: Dict[str, EvaluationMetricsV3] = {}
        self._catalog_shards: Dict[str, CatalogShardV3] = {}
        self._deletion_records: Dict[str, AccountDataDeletionStatusV3] = {}
        self._refresh_timestamps_by_scope: Dict[str, List[int]] = {}

        # Bounded caches with TTL
        self._user_cache_exp: Dict[str, float] = {}
        self._catalog_cache_exp: float = 0.0

        # Observable counters for quota governance
        self._fs_reads = 0
        self._fs_writes = 0
        self._cache_hits = 0
        self._cache_misses = 0

    def _get_db(self) -> Optional[Any]:
        if self._db_override is not None:
            return self._db_override
        try:
            base = get_ei_repository()
            return base._get_client() if hasattr(base, "_get_client") else None
        except Exception:
            return None

    def _require_db(self) -> Optional[Any]:
        db = self._get_db()
        if db is not None:
            return db
        if _requires_persistent_storage():
            raise EiPersistenceError("Persistent Firestore storage is required for EI 3.0 in this environment.")
        return None

    def _user_doc(self, db: Any, scope_key: str):
        return db.collection(f"{self._prefix}_ei_v3_users").document(_safe_doc_id(scope_key))

    def _events_col(self, db: Any, scope_key: str):
        return self._user_doc(db, scope_key).collection("events")

    def _feedback_col(self, db: Any, scope_key: str):
        return self._user_doc(db, scope_key).collection("feedback")

    def _meta_doc(self, db: Any, scope_key: str, doc_name: str):
        return self._user_doc(db, scope_key).collection("meta").document(doc_name)

    def _catalog_col(self, db: Any):
        return db.collection(f"{self._prefix}_ei_v3_catalog")

    @staticmethod
    def _batch_get(db: Any, refs: List[Any]) -> List[Any]:
        if not refs:
            return []
        snaps: List[Any] = []
        for idx in range(0, len(refs), 200):
            chunk = refs[idx : idx + 200]
            if hasattr(db, "get_all"):
                snaps.extend(list(db.get_all(chunk)))
            else:
                snaps.extend([r.get() for r in chunk])
        return snaps

    @staticmethod
    def _batch_set(db: Any, writes: List[Tuple[Any, Dict[str, Any], bool]]) -> int:
        if not writes:
            return 0
        count = 0
        for idx in range(0, len(writes), 400):
            chunk = writes[idx : idx + 400]
            if hasattr(db, "batch"):
                batch = db.batch()
                for ref, data, merge in chunk:
                    batch.set(ref, data, merge=merge)
                batch.commit()
            else:
                for ref, data, merge in chunk:
                    ref.set(data, merge=merge)
            count += len(chunk)
        return count

    @staticmethod
    def _batch_delete(db: Any, refs: List[Any]) -> int:
        if not refs:
            return 0
        count = 0
        for idx in range(0, len(refs), 400):
            chunk = refs[idx : idx + 400]
            if hasattr(db, "batch"):
                batch = db.batch()
                for ref in chunk:
                    batch.delete(ref)
                batch.commit()
            else:
                for ref in chunk:
                    ref.delete()
            count += len(chunk)
        return count

    def _evict_if_needed_locked(self) -> None:
        if len(self._user_cache_exp) > MAX_IN_MEMORY_USER_ENTRIES:
            oldest = sorted(self._user_cache_exp.items(), key=lambda kv: kv[1])[: MAX_IN_MEMORY_USER_ENTRIES // 4]
            for sk, _ in oldest:
                self._user_cache_exp.pop(sk, None)
                self._consent_by_scope.pop(sk, None)
                self._profiles_by_scope.pop(sk, None)
                self._snapshots_by_scope.pop(sk, None)

    # ------------------------------------------------------------------
    # Consent & User State Doc (1 Firestore read for consent + profile + lease)
    # ------------------------------------------------------------------

    def _load_user_doc_cached(self, scope_key: str) -> Optional[Dict[str, Any]]:
        db = self._require_db()
        if db is None:
            return None
        now = time.monotonic()
        with self._lock:
            exp = self._user_cache_exp.get(scope_key, 0.0)
            if now < exp and (scope_key in self._consent_by_scope or scope_key in self._profiles_by_scope):
                self._cache_hits += 1
                return None  # callers read directly from mirrored dicts
            self._cache_misses += 1

        try:
            snap = self._user_doc(db, scope_key).get()
            with self._lock:
                self._fs_reads += 1
                self._evict_if_needed_locked()
                self._user_cache_exp[scope_key] = time.monotonic() + USER_STATE_CACHE_TTL_SEC
                if not getattr(snap, "exists", False):
                    self._consent_by_scope.setdefault(
                        scope_key,
                        ConsentStateV3(scopeKey=scope_key, cloudPersonalizationConsent=True),
                    )
                    return {}
                data = snap.to_dict() or {}
                if isinstance(data.get("consent"), dict):
                    self._consent_by_scope[scope_key] = ConsentStateV3.model_validate(
                        {**data["consent"], "scopeKey": scope_key}
                    )
                if isinstance(data.get("profile"), dict):
                    self._profiles_by_scope[scope_key] = UserUnderstandingProfileV3.model_validate(
                        {**data["profile"], "scopeKey": scope_key}
                    )
                if isinstance(data.get("lease"), dict):
                    self._leases_by_scope[scope_key] = dict(data["lease"])
                return data
        except Exception as exc:
            raise EiPersistenceError(f"Firestore load_user_doc failed ({type(exc).__name__})") from exc

    def get_consent(self, scope_key: str) -> ConsentStateV3:
        self._load_user_doc_cached(scope_key)
        with self._lock:
            c = self._consent_by_scope.get(scope_key)
            if c is None:
                c = ConsentStateV3(scopeKey=scope_key, cloudPersonalizationConsent=True)
                self._consent_by_scope[scope_key] = c
            return c.model_copy(deep=True)

    def set_consent(self, scope_key: str, req: ConsentUpdateRequestV3) -> Tuple[ConsentStateV3, bool]:
        now = _utc_now_ms()
        updated = ConsentStateV3(
            scopeKey=scope_key,
            cloudPersonalizationConsent=bool(req.cloudPersonalizationConsent),
            consentExplicitlySet=True,
            consentUpdatedAtMs=now,
            consentSource=(req.consentSource or "android_settings")[:64],
        )
        snapshot_invalidated = False
        db = self._require_db()
        if db is not None:
            try:
                writes: List[Tuple[Any, Dict[str, Any], bool]] = [
                    (
                        self._user_doc(db, scope_key),
                        {"scopeKey": scope_key, "consent": updated.model_dump(mode="json")},
                        True,
                    )
                ]
                if not updated.cloudPersonalizationConsent and req.invalidateSnapshot:
                    self._batch_delete(db, [self._meta_doc(db, scope_key, "snapshot")])
                    snapshot_invalidated = True
                self._fs_writes += self._batch_set(db, writes)
            except Exception as exc:
                raise EiPersistenceError(f"Firestore set_consent failed ({type(exc).__name__})") from exc

        with self._lock:
            self._consent_by_scope[scope_key] = updated.model_copy(deep=True)
            self._user_cache_exp[scope_key] = time.monotonic() + USER_STATE_CACHE_TTL_SEC
            if not updated.cloudPersonalizationConsent and req.invalidateSnapshot:
                if self._snapshots_by_scope.pop(scope_key, None) is not None:
                    snapshot_invalidated = True
                if scope_key in self._profiles_by_scope:
                    self._profiles_by_scope[scope_key].consentActive = False
                    self._profiles_by_scope[scope_key].dirty = False
                    self._profiles_by_scope[scope_key].dirtySignalCount = 0
                self._leases_by_scope.pop(scope_key, None)
            elif updated.cloudPersonalizationConsent and scope_key in self._profiles_by_scope:
                self._profiles_by_scope[scope_key].consentActive = True
        return updated.model_copy(deep=True), snapshot_invalidated

    def get_profile(self, scope_key: str) -> Optional[UserUnderstandingProfileV3]:
        self._load_user_doc_cached(scope_key)
        with self._lock:
            prof = self._profiles_by_scope.get(scope_key)
            return prof.model_copy(deep=True) if prof else None

    def save_profile(self, scope_key: str, profile: UserUnderstandingProfileV3) -> UserUnderstandingProfileV3:
        stored = profile.model_copy(deep=True)
        stored.scopeKey = scope_key
        db = self._require_db()
        if db is not None:
            try:
                self._user_doc(db, scope_key).set(
                    {"scopeKey": scope_key, "profile": stored.model_dump(mode="json")},
                    merge=True,
                )
                with self._lock:
                    self._fs_writes += 1
            except Exception as exc:
                raise EiPersistenceError(f"Firestore save_profile failed ({type(exc).__name__})") from exc
        with self._lock:
            self._profiles_by_scope[scope_key] = stored.model_copy(deep=True)
            self._user_cache_exp[scope_key] = time.monotonic() + USER_STATE_CACHE_TTL_SEC
        return stored.model_copy(deep=True)

    # ------------------------------------------------------------------
    # Behavioural Event Ingestion (Idempotent + Partial Batch Ack + Dirty Flags)
    # ------------------------------------------------------------------

    def ingest_events(
        self,
        scope_key: str,
        events: List[EiV3Event],
        *,
        min_signals_for_refresh: int = 3,
    ) -> Tuple[List[str], List[str], List[RejectedEventV3], List[EiV3Event], UserUnderstandingProfileV3]:
        """Persists valid deduplicated events in batches, returning accepted/deduped/rejected IDs without running Gemini."""
        consent = self.get_consent(scope_key)
        if not consent.cloudPersonalizationConsent:
            rejected_consent = [RejectedEventV3(eventId=ev.eventId, reason="consent_withdrawn") for ev in events]
            existing_prof = self.get_profile(scope_key) or UserUnderstandingProfileV3(
                scopeKey=scope_key,
                consentActive=False,
            )
            return [], [], rejected_consent, [], existing_prof

        accepted_ids: List[str] = []
        deduped_ids: List[str] = []
        rejected: List[RejectedEventV3] = []
        candidates: List[EiV3Event] = []
        seen_in_batch: Set[str] = set()

        for ev in events:
            if not ev.eventId.strip() or not ev.signalType.strip():
                rejected.append(RejectedEventV3(eventId=ev.eventId or "unknown", reason="invalid_event_fields"))
                continue
            if ev.eventId in seen_in_batch:
                deduped_ids.append(ev.eventId)
                continue
            seen_in_batch.add(ev.eventId)
            candidates.append(ev)

        newly_accepted: List[EiV3Event] = []
        db = self._require_db()
        if db is not None and candidates:
            col = self._events_col(db, scope_key)
            try:
                refs = [col.document(_safe_doc_id(ev.eventId)) for ev in candidates]
                snaps = self._batch_get(db, refs)
                with self._lock:
                    self._fs_reads += len(refs)
                existing_docs = {getattr(s, "id", "") for s in snaps if getattr(s, "exists", False)}
                writes: List[Tuple[Any, Dict[str, Any], bool]] = []
                for ev, ref in zip(candidates, refs):
                    if _safe_doc_id(ev.eventId) in existing_docs:
                        deduped_ids.append(ev.eventId)
                        continue
                    writes.append((ref, ev.model_dump(mode="json"), False))
                    accepted_ids.append(ev.eventId)
                    newly_accepted.append(ev.model_copy(deep=True))
                if writes:
                    wcount = self._batch_set(db, writes)
                    with self._lock:
                        self._fs_writes += wcount
            except Exception as exc:
                raise EiPersistenceError(f"Firestore ingest_events failed ({type(exc).__name__})") from exc
        else:
            with self._lock:
                bucket = self._events_by_scope.setdefault(scope_key, {})
                for ev in candidates:
                    if ev.eventId in bucket:
                        deduped_ids.append(ev.eventId)
                        continue
                    bucket[ev.eventId] = ev.model_copy(deep=True)
                    accepted_ids.append(ev.eventId)
                    newly_accepted.append(ev.model_copy(deep=True))
                if len(bucket) > MAX_EVENTS_PER_USER:
                    old_keys = sorted(bucket.keys(), key=lambda k: bucket[k].createdAtMs)[:-MAX_EVENTS_PER_USER]
                    for ok in old_keys:
                        bucket.pop(ok, None)

        with self._lock:
            if db is not None:
                bucket = self._events_by_scope.setdefault(scope_key, {})
                for ev in newly_accepted:
                    bucket[ev.eventId] = ev.model_copy(deep=True)
                if len(bucket) > MAX_EVENTS_PER_USER:
                    old_keys = sorted(bucket.keys(), key=lambda k: bucket[k].createdAtMs)[:-MAX_EVENTS_PER_USER]
                    for ok in old_keys:
                        bucket.pop(ok, None)

            prof_opt = self._profiles_by_scope.get(scope_key)
            prof: UserUnderstandingProfileV3 = (
                prof_opt
                if prof_opt is not None
                else UserUnderstandingProfileV3(scopeKey=scope_key, consentActive=True)
            )
            if newly_accepted:
                max_ts = max(ev.createdAtMs for ev in newly_accepted)
                prof.dirty = True
                prof.dirtySignalCount += len(newly_accepted)
                prof.totalSignalsProcessed += len(newly_accepted)
                prof.lastSignalAtMs = max(prof.lastSignalAtMs, max_ts)
                prof.updatedAtMs = _utc_now_ms()
            self._profiles_by_scope[scope_key] = prof.model_copy(deep=True)

        if newly_accepted:
            self.save_profile(scope_key, prof)
        return accepted_ids, deduped_ids, rejected, newly_accepted, prof.model_copy(deep=True)

    def list_recent_events(self, scope_key: str, limit: int = 120) -> List[EiV3Event]:
        db = self._require_db()
        if db is not None:
            try:
                col = self._events_col(db, scope_key)
                fb_fs = _get_fb_firestore()
                direction = fb_fs.Query.DESCENDING if fb_fs and hasattr(fb_fs, "Query") else "DESCENDING"
                snaps = list(col.order_by("createdAtMs", direction=direction).limit(limit).stream())
                with self._lock:
                    self._fs_reads += max(1, len(snaps))
                events = [EiV3Event.model_validate(s.to_dict()) for s in snaps if isinstance(s.to_dict(), dict)]
                events.sort(key=lambda e: e.createdAtMs)
                return events
            except Exception as exc:
                raise EiPersistenceError(f"Firestore list_recent_events failed ({type(exc).__name__})") from exc
        with self._lock:
            items = list(self._events_by_scope.get(scope_key, {}).values())
            items.sort(key=lambda e: e.createdAtMs)
            return [e.model_copy(deep=True) for e in items[-limit:]]

    # ------------------------------------------------------------------
    # Distributed Single-Flight Refresh Lease & Snapshot Persistence
    # ------------------------------------------------------------------

    def try_acquire_refresh_lease(
        self,
        scope_key: str,
        *,
        owner_id: str,
        ttl_sec: float = 45.0,
        max_per_hour: int = 12,
    ) -> Tuple[bool, str]:
        """Acquires a Firestore-backed single-flight refresh lease and checks hourly rate limit."""
        now_ms = _utc_now_ms()
        hour_ago = now_ms - 3_600_000
        db = self._require_db()
        if db is not None:
            try:
                snap = self._user_doc(db, scope_key).get()
                with self._lock:
                    self._fs_reads += 1
                    data = snap.to_dict() or {} if getattr(snap, "exists", False) else {}
                    remote_lease = data.get("lease")
                    if isinstance(remote_lease, dict):
                        self._leases_by_scope[scope_key] = dict(remote_lease)
                    else:
                        self._leases_by_scope.pop(scope_key, None)
                    remote_ts = data.get("refreshTimestamps")
                    if isinstance(remote_ts, list):
                        merged = sorted({int(ts) for ts in remote_ts if isinstance(ts, (int, float)) and int(ts) >= hour_ago})
                        local = [ts for ts in self._refresh_timestamps_by_scope.get(scope_key, []) if ts >= hour_ago]
                        self._refresh_timestamps_by_scope[scope_key] = sorted(set(merged + local))
            except Exception as exc:
                logger.warning("Failed to read fresh refresh lease: %s", type(exc).__name__)

        with self._lock:
            recent_reqs = [ts for ts in self._refresh_timestamps_by_scope.get(scope_key, []) if ts >= hour_ago]
            self._refresh_timestamps_by_scope[scope_key] = recent_reqs
            if len(recent_reqs) >= max_per_hour:
                return False, "hourly_rate_limited"

            cur_lease = self._leases_by_scope.get(scope_key)
            if cur_lease and int(cur_lease.get("expiresAtMs") or 0) > now_ms:
                if cur_lease.get("ownerId") != owner_id:
                    return False, "lease_held"
            lease_doc = {
                "ownerId": owner_id,
                "acquiredAtMs": now_ms,
                "expiresAtMs": now_ms + int(ttl_sec * 1000),
            }
            self._leases_by_scope[scope_key] = lease_doc
            recent_reqs.append(now_ms)
            persisted_ts = recent_reqs[-max(max_per_hour, 24) :]
            self._refresh_timestamps_by_scope[scope_key] = persisted_ts

        if db is not None:
            try:
                self._user_doc(db, scope_key).set(
                    {"scopeKey": scope_key, "lease": lease_doc, "refreshTimestamps": persisted_ts},
                    merge=True,
                )
                with self._lock:
                    self._fs_writes += 1
            except Exception as exc:
                logger.warning("Failed to persist refresh lease: %s", type(exc).__name__)
        return True, owner_id

    def release_refresh_lease(self, scope_key: str, owner_id: str) -> None:
        with self._lock:
            cur = self._leases_by_scope.get(scope_key)
            if cur and cur.get("ownerId") != owner_id:
                return
            self._leases_by_scope.pop(scope_key, None)
        db = self._require_db()
        if db is not None:
            try:
                self._user_doc(db, scope_key).set({"lease": None}, merge=True)
                with self._lock:
                    self._fs_writes += 1
            except Exception:
                pass

    def get_snapshot(self, scope_key: str) -> Optional[HomepageCompositionV3]:
        with self._lock:
            exp = self._user_cache_exp.get(scope_key, 0.0)
            if time.monotonic() < exp and scope_key in self._snapshots_by_scope:
                self._cache_hits += 1
                return self._snapshots_by_scope[scope_key].model_copy(deep=True)
        db = self._require_db()
        if db is not None:
            try:
                snap = self._meta_doc(db, scope_key, "snapshot").get()
                with self._lock:
                    self._fs_reads += 1
                if getattr(snap, "exists", False):
                    data = snap.to_dict()
                    if isinstance(data, dict):
                        comp = HomepageCompositionV3.model_validate(data)
                        with self._lock:
                            self._snapshots_by_scope[scope_key] = comp.model_copy(deep=True)
                            self._user_cache_exp[scope_key] = time.monotonic() + USER_STATE_CACHE_TTL_SEC
                        return comp
            except Exception as exc:
                raise EiPersistenceError(f"Firestore get_snapshot failed ({type(exc).__name__})") from exc
        with self._lock:
            s = self._snapshots_by_scope.get(scope_key)
            return s.model_copy(deep=True) if s else None

    def save_snapshot(self, scope_key: str, snapshot: HomepageCompositionV3) -> HomepageCompositionV3:
        stored = snapshot.model_copy(deep=True)
        stored.scopeKey = scope_key
        db = self._require_db()
        if db is not None:
            try:
                self._meta_doc(db, scope_key, "snapshot").set(stored.model_dump(mode="json"))
                with self._lock:
                    self._fs_writes += 1
            except Exception as exc:
                raise EiPersistenceError(f"Firestore save_snapshot failed ({type(exc).__name__})") from exc
        with self._lock:
            self._snapshots_by_scope[scope_key] = stored.model_copy(deep=True)
            self._user_cache_exp[scope_key] = time.monotonic() + USER_STATE_CACHE_TTL_SEC
        return stored.model_copy(deep=True)

    # ------------------------------------------------------------------
    # Feedback & Evaluation Loop (Idempotent + Pre-Aggregated Metrics)
    # ------------------------------------------------------------------

    def ingest_feedback(
        self,
        scope_key: str,
        events: List[FeedbackEventV3],
    ) -> Tuple[List[str], List[str], EvaluationMetricsV3]:
        if not events:
            return [], [], self.get_evaluation_metrics(scope_key)

        accepted_ids: List[str] = []
        deduped_ids: List[str] = []
        unique: List[FeedbackEventV3] = []
        seen: Set[str] = set()
        for ev in events:
            if ev.feedbackId in seen:
                deduped_ids.append(ev.feedbackId)
                continue
            seen.add(ev.feedbackId)
            unique.append(ev)

        new_items: List[FeedbackEventV3] = []
        db = self._require_db()
        if db is not None and unique:
            col = self._feedback_col(db, scope_key)
            try:
                refs = [col.document(_safe_doc_id(ev.feedbackId)) for ev in unique]
                snaps = self._batch_get(db, refs)
                with self._lock:
                    self._fs_reads += len(refs)
                existing_ids = {getattr(s, "id", "") for s in snaps if getattr(s, "exists", False)}
                writes: List[Tuple[Any, Dict[str, Any], bool]] = []
                for ev, ref in zip(unique, refs):
                    if _safe_doc_id(ev.feedbackId) in existing_ids:
                        deduped_ids.append(ev.feedbackId)
                        continue
                    writes.append((ref, ev.model_dump(mode="json"), False))
                    accepted_ids.append(ev.feedbackId)
                    new_items.append(ev.model_copy(deep=True))
                if writes:
                    self._fs_writes += self._batch_set(db, writes)
            except Exception as exc:
                raise EiPersistenceError(f"Firestore ingest_feedback failed ({type(exc).__name__})") from exc
        else:
            with self._lock:
                bucket = self._feedback_by_scope.setdefault(scope_key, {})
                for ev in unique:
                    if ev.feedbackId in bucket:
                        deduped_ids.append(ev.feedbackId)
                        continue
                    bucket[ev.feedbackId] = ev.model_copy(deep=True)
                    accepted_ids.append(ev.feedbackId)
                    new_items.append(ev.model_copy(deep=True))
                if len(bucket) > MAX_FEEDBACK_PER_USER:
                    old = sorted(bucket.keys(), key=lambda k: bucket[k].createdAtMs)[:-MAX_FEEDBACK_PER_USER]
                    for ok in old:
                        bucket.pop(ok, None)

        metrics = self._apply_feedback_to_metrics(scope_key, new_items)
        if db is not None and new_items:
            try:
                self._meta_doc(db, scope_key, "metrics").set(metrics.model_dump(mode="json"))
                with self._lock:
                    self._fs_writes += 1
            except Exception:
                pass
        return accepted_ids, deduped_ids, metrics

    def _apply_feedback_to_metrics(self, scope_key: str, events: List[FeedbackEventV3]) -> EvaluationMetricsV3:
        with self._lock:
            m = self._metrics_by_scope.setdefault(scope_key, EvaluationMetricsV3()).model_copy(deep=True)
            strat_map = {k: dict(v) for k, v in m.strategyBreakdown.items()}
            rec_keys: Set[str] = {ev.mediaKey for ev in self._feedback_by_scope.get(scope_key, {}).values()}
            rec_genres: Set[str] = {
                g.lower()
                for ev in self._feedback_by_scope.get(scope_key, {}).values()
                for g in ev.genres
                if g.strip()
            }
            for ev in events:
                rec_keys.add(ev.mediaKey)
                for g in ev.genres:
                    if g.strip():
                        rec_genres.add(g.lower())
                strat = (ev.strategy or "unknown")[:48]
                sb = strat_map.setdefault(strat, {"impressions": 0, "opens": 0, "dismissals": 0, "completions": 0})
                if ev.action == "impression":
                    m.impressions += 1
                    sb["impressions"] = sb.get("impressions", 0) + 1
                elif ev.action == "open":
                    m.opens += 1
                    sb["opens"] = sb.get("opens", 0) + 1
                elif ev.action == "dismiss":
                    m.dismissals += 1
                    sb["dismissals"] = sb.get("dismissals", 0) + 1
                elif ev.action == "playback_start":
                    m.playbackStarts += 1
                elif ev.action == "playback_complete" or ev.completed:
                    m.completions += 1
                    sb["completions"] = sb.get("completions", 0) + 1
                elif ev.action == "watchlist_add":
                    m.watchlistAdds += 1
                if ev.watchDurationMs:
                    m.totalWatchDurationMs += int(ev.watchDurationMs)

            denom = max(1, m.impressions)
            m.openRate = round(m.opens / denom, 4)
            m.playbackConversionRate = round(m.playbackStarts / denom, 4)
            m.completionContributionRate = round(m.completions / denom, 4)
            m.watchlistConversionRate = round(m.watchlistAdds / denom, 4)
            m.dismissalRate = round(m.dismissals / denom, 4)
            m.uniqueRecommendedCount = len(rec_keys)
            m.uniqueGenresExploredCount = len(rec_genres)
            m.strategyBreakdown = strat_map
            self._metrics_by_scope[scope_key] = m
            return m.model_copy(deep=True)

    def get_evaluation_metrics(self, scope_key: str) -> EvaluationMetricsV3:
        db = self._require_db()
        if db is not None and scope_key not in self._metrics_by_scope:
            try:
                snap = self._meta_doc(db, scope_key, "metrics").get()
                with self._lock:
                    self._fs_reads += 1
                if getattr(snap, "exists", False) and isinstance(snap.to_dict(), dict):
                    loaded = EvaluationMetricsV3.model_validate(snap.to_dict())
                    with self._lock:
                        self._metrics_by_scope[scope_key] = loaded
            except Exception:
                pass
        with self._lock:
            return self._metrics_by_scope.get(scope_key, EvaluationMetricsV3()).model_copy(deep=True)

    # ------------------------------------------------------------------
    # Sharded Cloud Catalog Index (8 Shards, Bounded Reads & In-Memory Cache)
    # ------------------------------------------------------------------

    def _load_catalog_shards(self) -> Dict[str, CatalogShardV3]:
        now = time.monotonic()
        with self._lock:
            if self._catalog_shards and now < self._catalog_cache_exp:
                self._cache_hits += 1
                return {k: v.model_copy(deep=True) for k, v in self._catalog_shards.items()}
            self._cache_misses += 1

        db = self._require_db()
        if db is None:
            with self._lock:
                self._catalog_cache_exp = now + CATALOG_CACHE_TTL_SEC
                return {k: v.model_copy(deep=True) for k, v in self._catalog_shards.items()}

        refs = [self._catalog_col(db).document(f"shard_{i:02d}") for i in range(CATALOG_SHARD_COUNT)]
        try:
            snaps = self._batch_get(db, refs)
            with self._lock:
                self._fs_reads += len(refs)
                for i, snap in enumerate(snaps):
                    sid = f"shard_{i:02d}"
                    if getattr(snap, "exists", False) and isinstance(snap.to_dict(), dict):
                        self._catalog_shards[sid] = CatalogShardV3.model_validate(snap.to_dict())
                    elif sid not in self._catalog_shards:
                        self._catalog_shards[sid] = CatalogShardV3(shardId=sid)
                self._catalog_cache_exp = time.monotonic() + CATALOG_CACHE_TTL_SEC
                return {k: v.model_copy(deep=True) for k, v in self._catalog_shards.items()}
        except Exception as exc:
            logger.warning("Failed loading catalog shards: %s", type(exc).__name__)
            with self._lock:
                return {k: v.model_copy(deep=True) for k, v in self._catalog_shards.items()}

    def upsert_catalog_records(self, records: Sequence[CatalogRecordV3]) -> int:
        """Upserts deduplicated catalog items grouped by shard ID to minimize Firestore writes."""
        if not records:
            return 0
        shards = self._load_catalog_shards()
        dirty_shards: Set[str] = set()
        now_ms = _utc_now_ms()
        upserted = 0

        for rec in records:
            clean_key = (rec.mediaKey or "").strip()
            if not clean_key:
                continue
            sid = _shard_id_for_media_key(clean_key)
            shard = shards.get(sid) or CatalogShardV3(shardId=sid)
            existing = shard.records.get(clean_key)
            # Preserve existing 256-dim embedding if incoming passive scrape does not carry it and metadata version matches
            merged = rec.model_copy(deep=True)
            if merged.embedding256 is None and existing is not None and existing.embedding256 is not None:
                if not merged.metadataVersion or merged.metadataVersion == existing.metadataVersion:
                    merged.embedding256 = list(existing.embedding256)
                    merged.embeddingModel = existing.embeddingModel
            if existing is not None and existing.metadataVersion == merged.metadataVersion and existing.embedding256 == merged.embedding256:
                continue
            merged.updatedAtMs = merged.updatedAtMs or now_ms
            shard.records[clean_key] = merged
            shard.version += 1
            shard.updatedAtMs = now_ms
            shards[sid] = shard
            dirty_shards.add(sid)
            upserted += 1

        if not dirty_shards:
            return 0

        db = self._require_db()
        if db is not None:
            try:
                writes = [
                    (self._catalog_col(db).document(sid), shards[sid].model_dump(mode="json"), False)
                    for sid in dirty_shards
                ]
                wcount = self._batch_set(db, writes)
                with self._lock:
                    self._fs_writes += wcount
            except Exception as exc:
                raise EiPersistenceError(f"Firestore upsert_catalog_records failed ({type(exc).__name__})") from exc

        with self._lock:
            for sid in dirty_shards:
                self._catalog_shards[sid] = shards[sid].model_copy(deep=True)
            self._catalog_cache_exp = time.monotonic() + CATALOG_CACHE_TTL_SEC
        return upserted

    def list_all_catalog_records(self) -> List[CatalogRecordV3]:
        shards = self._load_catalog_shards()
        out: List[CatalogRecordV3] = []
        for shard in shards.values():
            for rec in shard.records.values():
                if rec.available:
                    out.append(rec)
        return out

    # ------------------------------------------------------------------
    # Full Idempotent Cascade Deletion (DELETE /ei/v3/account/data)
    # ------------------------------------------------------------------

    def delete_account_data(self, scope_key: str) -> AccountDataDeletionStatusV3:
        deletion_id = f"del_{uuid.uuid4().hex[:12]}"
        deleted_signals = 0
        deleted_profiles = 0
        deleted_snapshots = 0
        deleted_feedback = 0
        deleted_search = 0
        deleted_sync = 0

        db = self._require_db()
        if db is not None:
            try:
                event_snaps = list(self._events_col(db, scope_key).stream())
                fb_snaps = list(self._feedback_col(db, scope_key).stream())
                refs_to_delete: List[Any] = []
                for s in event_snaps:
                    d = s.to_dict() or {}
                    if d.get("signalType") == "SEARCH_QUERY" or d.get("searchQuery"):
                        deleted_search += 1
                    refs_to_delete.append(s.reference)
                    deleted_signals += 1
                for s in fb_snaps:
                    refs_to_delete.append(s.reference)
                    deleted_feedback += 1

                snap_ref = self._meta_doc(db, scope_key, "snapshot")
                metrics_ref = self._meta_doc(db, scope_key, "metrics")
                if getattr(snap_ref.get(), "exists", False):
                    deleted_snapshots += 1
                refs_to_delete.extend([snap_ref, metrics_ref])

                user_ref = self._user_doc(db, scope_key)
                if getattr(user_ref.get(), "exists", False):
                    deleted_profiles += 1
                refs_to_delete.append(user_ref)

                self._batch_delete(db, refs_to_delete)
            except Exception as exc:
                raise EiPersistenceError(f"Firestore delete_account_data failed ({type(exc).__name__})") from exc

        # Also clean legacy v2 profile/signals/sync items for this scope so zero active personalization traces remain
        try:
            v2_deleted = get_ei_repository().delete_scope_data(scope_key)
            if v2_deleted and deleted_profiles == 0:
                deleted_profiles += 1
        except Exception:
            pass

        with self._lock:
            ev_bucket = self._events_by_scope.pop(scope_key, {})
            if deleted_signals == 0:
                deleted_signals = len(ev_bucket)
                deleted_search = sum(
                    1 for e in ev_bucket.values() if e.signalType == "SEARCH_QUERY" or e.searchQuery
                )
            fb_bucket = self._feedback_by_scope.pop(scope_key, {})
            if deleted_feedback == 0:
                deleted_feedback = len(fb_bucket)
            if self._snapshots_by_scope.pop(scope_key, None) is not None and deleted_snapshots == 0:
                deleted_snapshots = 1
            if self._profiles_by_scope.pop(scope_key, None) is not None and deleted_profiles == 0:
                deleted_profiles = 1
            self._consent_by_scope.pop(scope_key, None)
            self._leases_by_scope.pop(scope_key, None)
            self._metrics_by_scope.pop(scope_key, None)
            self._user_cache_exp.pop(scope_key, None)
            self._refresh_timestamps_by_scope.pop(scope_key, None)

        status = AccountDataDeletionStatusV3(
            deletionId=deletion_id,
            scopeKey=scope_key,
            status="COMPLETED",
            deletedSignals=deleted_signals,
            deletedProfiles=deleted_profiles,
            deletedSnapshots=deleted_snapshots,
            deletedFeedback=deleted_feedback,
            deletedSyncItems=deleted_sync,
            deletedSearchRecords=deleted_search,
            idempotent=True,
            completedAtMs=_utc_now_ms(),
        )
        with self._lock:
            self._deletion_records[scope_key] = status
        return status

    def get_operational_stats(self) -> Dict[str, Any]:
        shards = self._catalog_shards if self._catalog_shards else {}
        total_records = sum(len(s.records) for s in shards.values())
        embedded_records = sum(
            1 for s in shards.values() for r in s.records.values() if r.embedding256 is not None
        )
        with self._lock:
            return {
                "catalog": CatalogIndexStatsV3(
                    shardCount=len(shards),
                    totalRecords=total_records,
                    embeddedRecords=embedded_records,
                    firestoreReads=self._fs_reads,
                    firestoreWrites=self._fs_writes,
                    inMemoryCacheHits=self._cache_hits,
                    inMemoryCacheMisses=self._cache_misses,
                ).model_dump(mode="json"),
                "activeCachedUsers": len(self._profiles_by_scope),
                "activeCachedSnapshots": len(self._snapshots_by_scope),
                "firestoreReads": self._fs_reads,
                "firestoreWrites": self._fs_writes,
            }


_v3_repo_lock = threading.Lock()
_v3_repo_singleton: Optional[EiV3Repository] = None


def get_ei_v3_repository() -> EiV3Repository:
    global _v3_repo_singleton
    with _v3_repo_lock:
        if _v3_repo_singleton is None:
            _v3_repo_singleton = EiV3Repository()
        return _v3_repo_singleton


def reset_ei_v3_repository_for_testing(repo: Optional[EiV3Repository] = None) -> EiV3Repository:
    global _v3_repo_singleton
    with _v3_repo_lock:
        _v3_repo_singleton = repo or EiV3Repository()
        return _v3_repo_singleton
