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
    CatalogIngestionStatusV3,
    CatalogRecordV3,
    CatalogShardV3,
    ConsentStateV3,
    ConsentUpdateRequestV3,
    EiV3Event,
    EvaluationMetricsV3,
    FeedbackEventV3,
    HomepageCompositionV3,
    ProviderPresenceV3,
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


def _catalog_norm_title(title: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in (title or "").lower())
    return " ".join(cleaned.split())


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
        self._provider_to_canonical: Dict[str, str] = {}
        self._ext_id_to_canonical: Dict[str, str] = {}
        self._title_year_to_canonical: Dict[str, str] = {}
        self._catalog_sync_status: CatalogIngestionStatusV3 = CatalogIngestionStatusV3()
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
    # Sharded Canonical Content Intelligence Index (8 Shards)
    # ------------------------------------------------------------------

    def _rebuild_catalog_indexes_locked(self) -> None:
        prov_map: Dict[str, str] = {}
        ext_map: Dict[str, str] = {}
        ty_map: Dict[str, str] = {}
        for shard in self._catalog_shards.values():
            for cid, rec in shard.records.items():
                if rec.mediaKey:
                    prov_map[rec.mediaKey] = cid
                if rec.providerId and rec.titleId:
                    prov_map[f"{rec.providerId}:{rec.titleId}"] = cid
                for pkey, pval in rec.providers.items():
                    prov_map[f"{pval.providerId}:{pval.providerItemId}"] = cid
                    if pval.mediaKey:
                        prov_map[pval.mediaKey] = cid
                    if pkey and ":" in pkey:
                        prov_map[pkey] = cid
                if rec.imdbId:
                    ext_map[f"imdb:{rec.imdbId.strip().lower()}"] = cid
                if rec.tmdbId:
                    ext_map[f"tmdb:{rec.tmdbId.strip().lower()}"] = cid
                norm = rec.normalizedTitle or _catalog_norm_title(rec.title)
                if norm and rec.releaseYear:
                    ctype = (rec.contentType or rec.format or "movie").lower()
                    ty_map[f"{ctype}:{norm}:{rec.releaseYear}"] = cid
        self._provider_to_canonical = prov_map
        self._ext_id_to_canonical = ext_map
        self._title_year_to_canonical = ty_map

    def invalidate_catalog_cache(self) -> None:
        with self._lock:
            self._catalog_shards.clear()
            self._provider_to_canonical.clear()
            self._ext_id_to_canonical.clear()
            self._title_year_to_canonical.clear()
            self._catalog_cache_exp = 0.0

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
                self._rebuild_catalog_indexes_locked()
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
                self._rebuild_catalog_indexes_locked()
                self._catalog_cache_exp = time.monotonic() + CATALOG_CACHE_TTL_SEC
                return {k: v.model_copy(deep=True) for k, v in self._catalog_shards.items()}
        except Exception as exc:
            logger.warning("Failed loading catalog shards: %s", type(exc).__name__)
            with self._lock:
                self._rebuild_catalog_indexes_locked()
                return {k: v.model_copy(deep=True) for k, v in self._catalog_shards.items()}

    def resolve_canonical_id(self, key_or_id: str) -> Optional[str]:
        clean = (key_or_id or "").strip()
        if not clean:
            return None
        shards = self._load_catalog_shards()
        with self._lock:
            for s in shards.values():
                if clean in s.records:
                    return clean
            if clean in self._provider_to_canonical:
                return self._provider_to_canonical[clean]
            lowered = clean.lower()
            if lowered in self._ext_id_to_canonical:
                return self._ext_id_to_canonical[lowered]
        return None

    def resolve_catalog_record(self, key_or_id: str) -> Optional[CatalogRecordV3]:
        cid = self.resolve_canonical_id(key_or_id)
        if not cid:
            return None
        shards = self._load_catalog_shards()
        sid = _shard_id_for_media_key(cid)
        shard = shards.get(sid)
        if shard and cid in shard.records:
            return shard.records[cid].model_copy(deep=True)
        for s in shards.values():
            if cid in s.records:
                return s.records[cid].model_copy(deep=True)
        return None

    def resolve_catalog_records_batch(self, keys_or_ids: Sequence[str]) -> Dict[str, CatalogRecordV3]:
        """Resolves multiple media/provider/canonical/external keys in a single shard load."""
        cleaned = [str(k).strip() for k in keys_or_ids if str(k).strip()]
        if not cleaned:
            return {}
        shards = self._load_catalog_shards()
        resolved: Dict[str, CatalogRecordV3] = {}
        with self._lock:
            for key in cleaned:
                if key in resolved:
                    continue
                cid: Optional[str] = None
                for s in shards.values():
                    if key in s.records:
                        cid = key
                        break
                if cid is None:
                    cid = self._provider_to_canonical.get(key)
                if cid is None:
                    cid = self._ext_id_to_canonical.get(key.lower())
                if not cid:
                    continue
                sid = _shard_id_for_media_key(cid)
                shard = shards.get(sid)
                rec = shard.records.get(cid) if shard else None
                if rec is None:
                    for s in shards.values():
                        if cid in s.records:
                            rec = s.records[cid]
                            break
                if rec is not None:
                    resolved[key] = rec.model_copy(deep=True)
        return resolved

    def resolve_provider_item_id(self, key_or_id: str, provider_id: str = "moviebox") -> Optional[str]:
        rec = self.resolve_catalog_record(key_or_id)
        if rec is None:
            return None
        p = rec.providers.get(provider_id)
        if p is not None and p.providerItemId:
            return p.providerItemId
        if rec.providerId == provider_id and rec.titleId:
            return rec.titleId
        prefix = f"{provider_id}:"
        if rec.mediaKey.startswith(prefix):
            return rec.mediaKey.removeprefix(prefix)
        return None

    @staticmethod
    def _merge_provider_presence(
        existing: Optional[ProviderPresenceV3],
        incoming: ProviderPresenceV3,
    ) -> ProviderPresenceV3:
        if existing is None:
            return incoming.model_copy(deep=True)
        merged = existing.model_copy(deep=True)
        merged.mediaKey = incoming.mediaKey or existing.mediaKey
        merged.detailPath = incoming.detailPath or existing.detailPath
        merged.catalogAvailable = incoming.catalogAvailable
        merged.providerAvailable = incoming.providerAvailable
        merged.lastVerifiedAtMs = max(existing.lastVerifiedAtMs, incoming.lastVerifiedAtMs)
        merged.metadataVersion = incoming.metadataVersion or existing.metadataVersion
        if incoming.dubs:
            merged.dubs = list(incoming.dubs)
        if incoming.streamStatus != "UNKNOWN":
            if incoming.streamVerifiedAtMs >= existing.streamVerifiedAtMs or existing.streamStatus == "UNKNOWN":
                merged.streamStatus = incoming.streamStatus
                merged.streamVerifiedAtMs = max(existing.streamVerifiedAtMs, incoming.streamVerifiedAtMs)
                merged.availabilityVersion = max(existing.availabilityVersion, incoming.availabilityVersion)
        if incoming.lastPlaybackSuccessAtMs > merged.lastPlaybackSuccessAtMs:
            merged.lastPlaybackSuccessAtMs = incoming.lastPlaybackSuccessAtMs
        if incoming.lastPlaybackFailureAtMs > merged.lastPlaybackFailureAtMs:
            merged.lastPlaybackFailureAtMs = incoming.lastPlaybackFailureAtMs
            merged.lastFailureCategory = incoming.lastFailureCategory or merged.lastFailureCategory
        return merged

    @classmethod
    def _merge_catalog_records(
        cls,
        existing: Optional[CatalogRecordV3],
        incoming: CatalogRecordV3,
        canonical_id: str,
        now_ms: int,
    ) -> CatalogRecordV3:
        if existing is None:
            merged = incoming.model_copy(deep=True)
            merged.canonicalId = canonical_id
            if not merged.providers and merged.providerId and merged.titleId:
                merged.providers[merged.providerId] = ProviderPresenceV3(
                    providerId=merged.providerId,
                    providerItemId=merged.titleId,
                    mediaKey=merged.mediaKey,
                    metadataVersion=merged.metadataVersion,
                    lastVerifiedAtMs=now_ms,
                )
            if merged.providers:
                merged.available = any(
                    p.catalogAvailable and p.providerAvailable and p.streamStatus != "UNAVAILABLE"
                    for p in merged.providers.values()
                )
            merged.lastIndexedAtMs = merged.lastIndexedAtMs or now_ms
            merged.updatedAtMs = merged.updatedAtMs or now_ms
            return merged

        merged = existing.model_copy(deep=True)
        merged.canonicalId = canonical_id
        merged.imdbId = existing.imdbId or incoming.imdbId
        merged.tmdbId = existing.tmdbId or incoming.tmdbId
        merged.title = incoming.title if len(incoming.title) >= len(existing.title) else existing.title
        merged.normalizedTitle = incoming.normalizedTitle or existing.normalizedTitle or _catalog_norm_title(merged.title)
        merged.originalTitle = existing.originalTitle or incoming.originalTitle
        alt = list(dict.fromkeys([*existing.alternativeTitles, *incoming.alternativeTitles]))
        if incoming.title and incoming.title != merged.title and incoming.title not in alt:
            alt.append(incoming.title)
        merged.alternativeTitles = alt[:16]
        if len(incoming.synopsis) > len(existing.synopsis):
            merged.synopsis = incoming.synopsis
        merged.genres = list(dict.fromkeys([*existing.genres, *incoming.genres]))[:16]
        merged.themes = list(dict.fromkeys([*existing.themes, *incoming.themes]))[:16]
        merged.narrativeCharacteristics = list(
            dict.fromkeys([*existing.narrativeCharacteristics, *incoming.narrativeCharacteristics])
        )[:16]
        merged.keywords = list(dict.fromkeys([*existing.keywords, *incoming.keywords]))[:24]
        merged.cast = incoming.cast[:16] if len(incoming.cast) >= len(existing.cast) else existing.cast
        merged.directors = incoming.directors[:8] if len(incoming.directors) >= len(existing.directors) else existing.directors
        merged.creators = incoming.creators[:8] if len(incoming.creators) >= len(existing.creators) else existing.creators
        merged.writers = incoming.writers[:8] if len(incoming.writers) >= len(existing.writers) else existing.writers
        if len(incoming.seasons) >= len(existing.seasons) and incoming.seasons:
            merged.seasons = [s.model_copy(deep=True) for s in incoming.seasons]
        merged.episodeCount = incoming.episodeCount or existing.episodeCount
        merged.releaseDate = incoming.releaseDate or existing.releaseDate
        merged.releaseYear = incoming.releaseYear or existing.releaseYear
        merged.country = incoming.country or existing.country
        merged.language = incoming.language or existing.language
        # Merge separated original-language / regional / track fields with confidence preference
        if incoming.originalLanguageCode and (
            not existing.originalLanguageCode
            or incoming.regionalOriginConfidence >= existing.regionalOriginConfidence
        ):
            merged.originalLanguageCode = incoming.originalLanguageCode
            merged.originalLanguageName = incoming.originalLanguageName or existing.originalLanguageName
        elif not merged.originalLanguageName and incoming.originalLanguageName:
            merged.originalLanguageName = incoming.originalLanguageName

        merged.audioLanguages = list(dict.fromkeys([*existing.audioLanguages, *incoming.audioLanguages]))[:16]
        merged.subtitleLanguages = list(dict.fromkeys([*existing.subtitleLanguages, *incoming.subtitleLanguages]))[:16]
        merged.productionCountries = list(
            dict.fromkeys([*existing.productionCountries, *incoming.productionCountries])
        )[:12]
        merged.cinemaIndustryClusters = list(
            dict.fromkeys([*existing.cinemaIndustryClusters, *incoming.cinemaIndustryClusters])
        )[:8]
        merged.regionalOriginConfidence = round(
            max(existing.regionalOriginConfidence, incoming.regionalOriginConfidence),
            3,
        )
        merged.regionalOriginSources = list(
            dict.fromkeys([*existing.regionalOriginSources, *incoming.regionalOriginSources])
        )[:12]
        merged.runtimeMinutes = incoming.runtimeMinutes or existing.runtimeMinutes
        merged.franchiseStem = incoming.franchiseStem or existing.franchiseStem
        merged.relatedKeys = list(dict.fromkeys([*existing.relatedKeys, *incoming.relatedKeys]))[:16]
        merged.relatedCanonicalIds = list(
            dict.fromkeys([*existing.relatedCanonicalIds, *incoming.relatedCanonicalIds])
        )[:16]
        merged.posterUrl = existing.posterUrl or incoming.posterUrl
        merged.backdropUrl = existing.backdropUrl or incoming.backdropUrl
        merged.artworkRefs = {**existing.artworkRefs, **incoming.artworkRefs}
        merged.imdbRating = incoming.imdbRating if incoming.imdbRating is not None else existing.imdbRating
        merged.popularityScore = max(existing.popularityScore, incoming.popularityScore)

        merged_providers: Dict[str, ProviderPresenceV3] = {
            k: v.model_copy(deep=True) for k, v in existing.providers.items()
        }
        inc_providers = dict(incoming.providers)
        if not inc_providers and incoming.providerId and incoming.titleId:
            inc_providers[incoming.providerId] = ProviderPresenceV3(
                providerId=incoming.providerId,
                providerItemId=incoming.titleId,
                mediaKey=incoming.mediaKey,
                metadataVersion=incoming.metadataVersion,
                lastVerifiedAtMs=now_ms,
            )
        for pid, pval in inc_providers.items():
            merged_providers[pid] = cls._merge_provider_presence(merged_providers.get(pid), pval)
        merged.providers = merged_providers
        if merged_providers:
            merged.available = any(
                p.catalogAvailable and p.providerAvailable and p.streamStatus != "UNAVAILABLE"
                for p in merged_providers.values()
            )
        else:
            merged.available = incoming.available

        hyd_rank = {"BASIC": 0, "PARTIAL": 1, "COMPLETE": 2}
        if hyd_rank.get(incoming.hydrationStatus, 0) >= hyd_rank.get(existing.hydrationStatus, 0):
            merged.hydrationStatus = incoming.hydrationStatus
        merged.hydratedAtMs = max(existing.hydratedAtMs, incoming.hydratedAtMs)
        merged.hydrationAttempts = max(existing.hydrationAttempts, incoming.hydrationAttempts)
        merged.lastHydrationAttemptAtMs = max(existing.lastHydrationAttemptAtMs, incoming.lastHydrationAttemptAtMs)
        merged.lastHydrationError = incoming.lastHydrationError or existing.lastHydrationError

        if incoming.enrichmentStatus == "COMPLETED" and incoming.enrichedAtMs >= existing.enrichedAtMs:
            merged.enrichmentStatus = "COMPLETED"
            merged.enrichedAtMs = incoming.enrichedAtMs
            merged.enrichmentModel = incoming.enrichmentModel or existing.enrichmentModel
            merged.enrichmentError = ""
            merged.enrichmentSources = list(dict.fromkeys([*existing.enrichmentSources, *incoming.enrichmentSources]))[:12]
        elif incoming.enrichmentStatus == "FAILED" and existing.enrichmentStatus != "COMPLETED":
            merged.enrichmentStatus = "FAILED"
            merged.enrichmentError = incoming.enrichmentError
        merged.enrichmentAttempts = max(existing.enrichmentAttempts, incoming.enrichmentAttempts)
        merged.metadataConfidence = max(existing.metadataConfidence, incoming.metadataConfidence)

        # Preserve last valid embedding when incoming does not supply a newer validated one
        if incoming.embedding256 is not None:
            merged.embedding256 = list(incoming.embedding256)
            merged.embeddingModel = incoming.embeddingModel or existing.embeddingModel
            merged.embeddingVersion = max(existing.embeddingVersion, incoming.embeddingVersion)
            merged.embeddingDimensionality = incoming.embeddingDimensionality
            merged.embeddingSourceMetadataVersion = incoming.embeddingSourceMetadataVersion or incoming.metadataVersion
            merged.embeddingGeneratedAtMs = incoming.embeddingGeneratedAtMs or now_ms

        merged.metadataVersion = incoming.metadataVersion or existing.metadataVersion
        merged.lastIndexedAtMs = now_ms
        merged.updatedAtMs = now_ms
        return merged

    def upsert_catalog_records(self, records: Sequence[CatalogRecordV3]) -> int:
        """Upserts deduplicated canonical catalog items grouped deterministically by canonicalId across 8 shards."""
        if not records:
            return 0
        with self._lock:
            shards = self._load_catalog_shards()
            dirty_shards: Set[str] = set()
            now_ms = _utc_now_ms()
            upserted = 0

            for rec in records:
                # Resolve canonical identity deterministically
                target_cid: Optional[str] = None
                if rec.canonicalId:
                    for s in shards.values():
                        if rec.canonicalId in s.records:
                            target_cid = rec.canonicalId
                            break
                if target_cid is None and rec.imdbId:
                    target_cid = self._ext_id_to_canonical.get(f"imdb:{rec.imdbId.strip().lower()}")
                if target_cid is None and rec.tmdbId:
                    target_cid = self._ext_id_to_canonical.get(f"tmdb:{rec.tmdbId.strip().lower()}")
                if target_cid is None and rec.mediaKey:
                    target_cid = self._provider_to_canonical.get(rec.mediaKey)
                if target_cid is None:
                    for pval in rec.providers.values():
                        cand = self._provider_to_canonical.get(f"{pval.providerId}:{pval.providerItemId}")
                        if cand:
                            target_cid = cand
                            break
                if target_cid is None and rec.releaseYear:
                    norm = rec.normalizedTitle or _catalog_norm_title(rec.title)
                    ctype = (rec.contentType or rec.format or "movie").lower()
                    if norm:
                        target_cid = self._title_year_to_canonical.get(f"{ctype}:{norm}:{rec.releaseYear}")

                canonical_id = (target_cid or rec.canonicalId or rec.mediaKey).strip()
                if not canonical_id:
                    continue

                sid = _shard_id_for_media_key(canonical_id)
                shard = shards.get(sid) or CatalogShardV3(shardId=sid)
                existing = shard.records.get(canonical_id)

                # Clean up any legacy non-canonical duplicate keyed by raw mediaKey (e.g. "moviebox:123")
                for old_sid, old_shard in shards.items():
                    if rec.mediaKey and rec.mediaKey != canonical_id and rec.mediaKey in old_shard.records:
                        legacy = old_shard.records.pop(rec.mediaKey)
                        if existing is None:
                            existing = legacy
                        dirty_shards.add(old_sid)

                merged = self._merge_catalog_records(existing, rec, canonical_id, now_ms)
                if (
                    existing is not None
                    and existing.metadataVersion == merged.metadataVersion
                    and existing.embedding256 == merged.embedding256
                    and existing.providers == merged.providers
                    and existing.hydrationStatus == merged.hydrationStatus
                    and existing.enrichmentStatus == merged.enrichmentStatus
                    and existing.available == merged.available
                    and canonical_id in shard.records
                ):
                    continue

                shard.records[canonical_id] = merged
                shard.version += 1
                shard.updatedAtMs = now_ms
                shards[sid] = shard
                dirty_shards.add(sid)
                upserted += 1
                self._catalog_shards = shards
                self._rebuild_catalog_indexes_locked()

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
                    self._fs_writes += wcount
                except Exception as exc:
                    raise EiPersistenceError(f"Firestore upsert_catalog_records failed ({type(exc).__name__})") from exc

            self._catalog_shards = shards
            self._rebuild_catalog_indexes_locked()
            self._catalog_cache_exp = time.monotonic() + CATALOG_CACHE_TTL_SEC
            return upserted

    def record_provider_stream_outcome(
        self,
        provider_id: str,
        provider_item_id: str,
        *,
        playable: Optional[bool],
        failure_category: str = "",
        transient: bool = False,
    ) -> Optional[CatalogRecordV3]:
        """Records playback/stream verification outcome on a provider presence without mutating unrelated providers."""
        now_ms = _utc_now_ms()
        pkey = f"{provider_id}:{provider_item_id}"
        cid = self.resolve_canonical_id(pkey)
        if not cid:
            return None
        with self._lock:
            shards = self._load_catalog_shards()
            sid = _shard_id_for_media_key(cid)
            shard = shards.get(sid)
            if shard is None or cid not in shard.records:
                return None
            rec = shard.records[cid].model_copy(deep=True)
            pres = rec.providers.get(provider_id) or ProviderPresenceV3(
                providerId=provider_id,
                providerItemId=provider_item_id,
                mediaKey=pkey,
            )
            pres = pres.model_copy(deep=True)
            pres.lastVerifiedAtMs = now_ms
            pres.availabilityVersion += 1
            if playable is True:
                pres.streamStatus = "PLAYABLE"
                pres.providerAvailable = True
                pres.streamVerifiedAtMs = now_ms
                pres.lastPlaybackSuccessAtMs = now_ms
                pres.lastFailureCategory = ""
            elif playable is False and not transient:
                pres.streamStatus = "UNAVAILABLE"
                pres.streamVerifiedAtMs = now_ms
                pres.lastPlaybackFailureAtMs = now_ms
                pres.lastFailureCategory = (failure_category or "unavailable")[:64]
            else:
                # Transient failure (429/5xx/network/auth): do NOT mark UNAVAILABLE
                pres.lastPlaybackFailureAtMs = now_ms
                pres.lastFailureCategory = (failure_category or "transient")[:64]
            rec.providers[provider_id] = pres
            rec.available = any(
                p.catalogAvailable and p.providerAvailable and p.streamStatus != "UNAVAILABLE"
                for p in rec.providers.values()
            )
            rec.updatedAtMs = now_ms
            shard.records[cid] = rec
            shard.version += 1
            shard.updatedAtMs = now_ms
            shards[sid] = shard

            db = self._require_db()
            if db is not None:
                try:
                    self._catalog_col(db).document(sid).set(shard.model_dump(mode="json"), merge=False)
                    self._fs_writes += 1
                except Exception as exc:
                    raise EiPersistenceError(
                        f"Firestore record_provider_stream_outcome failed ({type(exc).__name__})"
                    ) from exc

            self._catalog_shards = shards
            self._rebuild_catalog_indexes_locked()
            self._catalog_cache_exp = time.monotonic() + CATALOG_CACHE_TTL_SEC
            return rec.model_copy(deep=True)

    def list_all_catalog_records(self, *, include_unavailable: bool = False) -> List[CatalogRecordV3]:
        shards = self._load_catalog_shards()
        out: List[CatalogRecordV3] = []
        for shard in shards.values():
            for rec in shard.records.values():
                if include_unavailable or rec.available:
                    out.append(rec)
        return out

    # ------------------------------------------------------------------
    # Catalog Sync State & Concurrency Lock
    # ------------------------------------------------------------------

    def get_catalog_sync_state(self) -> CatalogIngestionStatusV3:
        db = self._require_db()
        if db is not None:
            try:
                snap = self._catalog_col(db).document("sync_state").get()
                with self._lock:
                    self._fs_reads += 1
                    if getattr(snap, "exists", False) and isinstance(snap.to_dict(), dict):
                        self._catalog_sync_status = CatalogIngestionStatusV3.model_validate(snap.to_dict())
            except Exception as exc:
                logger.warning("Failed reading catalog sync_state: %s", type(exc).__name__)
        with self._lock:
            return self._catalog_sync_status.model_copy(deep=True)

    def save_catalog_sync_state(self, state: CatalogIngestionStatusV3) -> CatalogIngestionStatusV3:
        stored = state.model_copy(deep=True)
        db = self._require_db()
        if db is not None:
            try:
                self._catalog_col(db).document("sync_state").set(stored.model_dump(mode="json"), merge=False)
                with self._lock:
                    self._fs_writes += 1
            except Exception as exc:
                raise EiPersistenceError(f"Firestore save_catalog_sync_state failed ({type(exc).__name__})") from exc
        with self._lock:
            self._catalog_sync_status = stored
            return stored.model_copy(deep=True)

    def try_acquire_catalog_sync_lock(self, owner_id: str, ttl_sec: float = 55.0) -> Tuple[bool, CatalogIngestionStatusV3]:
        now_ms = _utc_now_ms()
        cur = self.get_catalog_sync_state()
        if cur.lockOwner and cur.lockOwner != owner_id and cur.lockExpiresAtMs > now_ms:
            return False, cur
        cur.lockOwner = owner_id
        cur.lockExpiresAtMs = now_ms + int(ttl_sec * 1000)
        cur.status = "RUNNING"
        cur.lastAttemptAtMs = now_ms
        saved = self.save_catalog_sync_state(cur)
        return True, saved

    def release_catalog_sync_lock(self, owner_id: str, final_state: Optional[CatalogIngestionStatusV3] = None) -> CatalogIngestionStatusV3:
        state = (final_state or self.get_catalog_sync_state()).model_copy(deep=True)
        if state.lockOwner in ("", owner_id):
            state.lockOwner = ""
            state.lockExpiresAtMs = 0
        return self.save_catalog_sync_state(state)

    def get_catalog_index_stats(self) -> CatalogIndexStatsV3:
        shards = self._catalog_shards if self._catalog_shards else {}
        all_recs = [r for s in shards.values() for r in s.records.values()]
        total_records = len(all_recs)
        total_prov = sum(max(1, len(r.providers)) for r in all_recs)
        hydrated = sum(1 for r in all_recs if r.hydrationStatus in ("PARTIAL", "COMPLETE"))
        enriched = sum(1 for r in all_recs if r.enrichmentStatus == "COMPLETED")
        embedded = sum(1 for r in all_recs if r.embedding256 is not None)
        playable = sum(1 for r in all_recs if any(p.streamStatus == "PLAYABLE" for p in r.providers.values()))
        unavail = sum(1 for r in all_recs if not r.available)
        with self._lock:
            return CatalogIndexStatsV3(
                shardCount=len(shards),
                totalRecords=total_records,
                totalProviderMappings=total_prov,
                hydratedRecords=hydrated,
                enrichedRecords=enriched,
                embeddedRecords=embedded,
                playableVerifiedRecords=playable,
                unavailableRecords=unavail,
                firestoreReads=self._fs_reads,
                firestoreWrites=self._fs_writes,
                inMemoryCacheHits=self._cache_hits,
                inMemoryCacheMisses=self._cache_misses,
            )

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
        cat_stats = self.get_catalog_index_stats()
        with self._lock:
            sync_stat = self._catalog_sync_status.model_dump(mode="json")
            return {
                "catalog": cat_stats.model_dump(mode="json"),
                "catalogSync": sync_stat,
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
