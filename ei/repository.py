"""Firestore and in-memory persistence for Experience Intelligence 2.0 profiles, signals, catalogue metadata, and sync."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Protocol, Sequence, Set, Tuple

from config.auth import get_firebase_app
from ei.models import (
    CloudUserProfile,
    EiSignalEvent,
    MediaContentProfileV2,
    SyncEntityEnvelope,
)

logger = logging.getLogger("laterbox_ei.repository")

_SDK_SENTINEL = object()
_fb_firestore_mod: Any = _SDK_SENTINEL
_v1_modules: Any = _SDK_SENTINEL
_sdk_lock = threading.Lock()
_FIRESTORE_RPC_TIMEOUT_SEC = 10.0


class EiPersistenceError(RuntimeError):
    """Raised when persistent Firestore storage is required or active and fails."""


def _requires_persistent_storage() -> bool:
    explicit = os.environ.get("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", "").strip().lower()
    if explicit in {"1", "true", "yes"}:
        return True
    if explicit in {"0", "false", "no"}:
        return False
    return bool(
        os.environ.get("K_SERVICE", "").strip()
        or os.environ.get("VERCEL_ENV", "").strip().lower() == "production"
    )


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


def _get_firestore_v1_modules() -> Tuple[Any, Any, Any]:
    global _v1_modules
    if _v1_modules is not _SDK_SENTINEL:
        return _v1_modules
    with _sdk_lock:
        if _v1_modules is _SDK_SENTINEL:
            try:
                from google.cloud import firestore_v1
                from google.cloud.firestore_v1.services.firestore import client as gapic_client
                from google.cloud.firestore_v1.services.firestore.transports import rest as fs_rest

                _v1_modules = (firestore_v1, gapic_client, fs_rest)
            except Exception:  # pragma: no cover
                _v1_modules = (None, None, None)
    return _v1_modules


def _safe_doc_id(raw: str) -> str:
    source = raw or ""
    clean = re.sub(r"[^A-Za-z0-9._:-]+", "_", source.strip()) or "unknown"
    if len(clean) <= 150:
        return clean
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:24]
    return f"{clean[:120]}_{digest}"


def _batch_get_docs(db: Any, refs: Sequence[Any], *, chunk_size: int = 200) -> List[Any]:
    if not refs:
        return []
    snaps: List[Any] = []
    use_get_all = hasattr(db, "get_all")
    for idx in range(0, len(refs), chunk_size):
        chunk = list(refs[idx : idx + chunk_size])
        if use_get_all:
            snaps.extend(list(db.get_all(chunk)))
        else:
            snaps.extend(r.get() for r in chunk)
    return snaps


def _batch_set_docs(
    db: Any,
    writes: Sequence[Tuple[Any, Dict[str, Any], bool]],
    *,
    chunk_size: int = 400,
) -> int:
    if not writes:
        return 0
    count = 0
    use_batch = hasattr(db, "batch")
    for idx in range(0, len(writes), chunk_size):
        chunk = writes[idx : idx + chunk_size]
        if use_batch:
            batch = db.batch()
            for ref, data, merge in chunk:
                batch.set(ref, data, merge=merge)
            batch.commit()
        else:
            for ref, data, merge in chunk:
                ref.set(data, merge=merge)
        count += len(chunk)
    return count


def _batch_delete_docs(db: Any, refs: Sequence[Any], *, chunk_size: int = 400) -> int:
    if not refs:
        return 0
    count = 0
    use_batch = hasattr(db, "batch")
    for idx in range(0, len(refs), chunk_size):
        chunk = refs[idx : idx + chunk_size]
        if use_batch:
            batch = db.batch()
            for ref in chunk:
                batch.delete(ref)
            batch.commit()
        else:
            for ref in chunk:
                ref.delete()
        count += len(chunk)
    return count


def _detect_storage_backend(db: Any) -> str:
    if db is None:
        return "in_memory"
    try:
        from storage.sqlite_firestore import is_sqlite_backend_enabled

        if is_sqlite_backend_enabled():
            return "sqlite"
    except Exception:
        pass
    return "firestore"


@contextmanager
def translate_ei_persistence_errors(
    *,
    repository: str,
    collection: str,
    unavailable_code: str,
    noun: str,
    log: logging.Logger,
    allow_cached_reads: bool = False,
) -> Iterator[None]:
    from fastapi import HTTPException

    from firestore_telemetry import (
        get_firestore_quota_retry_after,
        is_firestore_quota_error,
        trip_firestore_quota_breaker,
    )
    from storage.sqlite_firestore import is_sqlite_backend_enabled

    def _quota_http(retry_after: int) -> HTTPException:
        return HTTPException(
            status_code=429,
            detail={
                "code": "firestore_quota_exceeded",
                "message": f"Experience Intelligence {noun} is temporarily throttled due to Firestore quota.",
                "retry_after_seconds": retry_after,
            },
            headers={"Retry-After": str(retry_after)},
        )

    if not allow_cached_reads and not is_sqlite_backend_enabled():
        retry_after = get_firestore_quota_retry_after(record_short_circuit=True)
        if retry_after > 0:
            raise _quota_http(retry_after)
    try:
        yield
    except EiPersistenceError as exc:
        if is_firestore_quota_error(exc):
            backoff = trip_firestore_quota_breaker(repository=repository, collection=collection)
            raise _quota_http(backoff) from exc
        cause_name = type(exc.__cause__).__name__ if exc.__cause__ is not None else type(exc).__name__
        if repository == "ei_v3":
            log.warning("EI v3 persistence error (%s): %s", cause_name, str(exc)[:160])
        else:
            log.warning("EI v2 persistence error (%s)", cause_name)
        raise HTTPException(
            status_code=503,
            detail={
                "code": unavailable_code,
                "message": f"Experience Intelligence {noun} is temporarily unavailable.",
            },
        ) from exc


def _encode_sync_cursor(updated_at_ms: int, entity_key: str) -> str:
    payload = json.dumps({"ts": int(updated_at_ms), "k": entity_key}, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def _decode_sync_cursor(token: Optional[str]) -> Optional[Tuple[int, str]]:
    raw = (token or "").strip()
    if not raw:
        return None
    try:
        padded = raw + "=" * (-len(raw) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if isinstance(data, dict) and "ts" in data and "k" in data:
            return int(data["ts"]), str(data["k"])
    except Exception:
        return None
    return None


def _utc_now_ms() -> int:
    return int(time.time() * 1000)


_WATCH_CYCLE_STATUS_RANK: Dict[str, int] = {
    "ACTIVE": 1,
    "IN_PROGRESS": 1,
    "PAUSED": 1,
    "ABANDONED": 2,
    "COMPLETED": 3,
}


def _safe_nonneg_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        iv = int(val)
        return iv if iv >= 0 else None
    except (TypeError, ValueError):
        return None


def _merge_single_cycle_dict(existing: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    ex_status = str(existing.get("status") or "").strip().upper()
    in_status = str(incoming.get("status") or "").strip().upper()
    ex_rank = _WATCH_CYCLE_STATUS_RANK.get(ex_status, 0)
    in_rank = _WATCH_CYCLE_STATUS_RANK.get(in_status, 0)
    ex_ts = _safe_nonneg_int(existing.get("updatedAtMs") or existing.get("completedAtMs") or existing.get("startedAtMs")) or 0
    in_ts = _safe_nonneg_int(incoming.get("updatedAtMs") or incoming.get("completedAtMs") or incoming.get("startedAtMs")) or 0

    if ex_rank > in_rank:
        base = dict(existing)
        other = incoming
    elif in_rank > ex_rank:
        base = dict(incoming)
        other = existing
    elif in_ts >= ex_ts:
        base = dict(incoming)
        other = existing
    else:
        base = dict(existing)
        other = incoming

    for k, v in other.items():
        if base.get(k) is None and v is not None:
            base[k] = v

    if ex_rank >= 3 or in_rank >= 3:
        base["status"] = "COMPLETED"
    completed_vals = [
        x for x in (_safe_nonneg_int(existing.get("completedAtMs")), _safe_nonneg_int(incoming.get("completedAtMs"))) if x is not None
    ]
    if completed_vals:
        base["completedAtMs"] = max(completed_vals)
    rewatch_vals = [
        x for x in (_safe_nonneg_int(existing.get("verifiedRewatchCount")), _safe_nonneg_int(incoming.get("verifiedRewatchCount"))) if x is not None
    ]
    if rewatch_vals:
        base["verifiedRewatchCount"] = max(rewatch_vals)
    if ex_ts or in_ts:
        base["updatedAtMs"] = max(ex_ts, in_ts)
    return base


def _merge_sync_entity_dicts(
    existing: Optional[Dict[str, Any]],
    incoming: Dict[str, Any],
) -> Tuple[bool, Dict[str, Any]]:
    """Merges sync envelopes with monotonic guarantees for movie_watch_cycle and movie_watch_history."""
    if existing is None:
        return True, dict(incoming)

    etype = str(incoming.get("entityType") or existing.get("entityType") or "")
    ex_ts = int(existing.get("updatedAtMs") or 0)
    in_ts = int(incoming.get("updatedAtMs") or 0)

    if etype == "movie_watch_cycle":
        ex_payload = existing.get("payload") if isinstance(existing.get("payload"), dict) else {}
        in_payload = incoming.get("payload") if isinstance(incoming.get("payload"), dict) else {}
        ex_cycles_raw = ex_payload.get("cycles")
        in_cycles_raw = in_payload.get("cycles")

        if isinstance(ex_cycles_raw, list) or isinstance(in_cycles_raw, list):
            cycle_map: Dict[str, Dict[str, Any]] = {}
            for src_list in (ex_cycles_raw or [], in_cycles_raw or []):
                if not isinstance(src_list, list):
                    continue
                for entry in src_list:
                    if not isinstance(entry, dict):
                        continue
                    cid = str(entry.get("cycleId") or entry.get("id") or "").strip()
                    if not cid:
                        continue
                    if cid in cycle_map:
                        cycle_map[cid] = _merge_single_cycle_dict(cycle_map[cid], entry)
                    else:
                        cycle_map[cid] = dict(entry)
            merged_env = dict(incoming if in_ts >= ex_ts else existing)
            merged_payload = dict(ex_payload)
            merged_payload.update(in_payload if in_ts >= ex_ts else {})
            merged_payload["cycles"] = list(cycle_map.values())
            merged_env["payload"] = merged_payload
            merged_env["updatedAtMs"] = max(ex_ts, in_ts)
            merged_env["deleted"] = False
            if merged_env == existing:
                return False, existing
            return True, merged_env

        # Single-cycle envelope keyed by entityId/cycleId
        merged_payload = _merge_single_cycle_dict(ex_payload, in_payload)
        ex_status = str(ex_payload.get("status") or "").strip().upper()
        ex_rank = _WATCH_CYCLE_STATUS_RANK.get(ex_status, 0)
        merged_env = dict(incoming if in_ts >= ex_ts else existing)
        merged_env["payload"] = merged_payload
        merged_env["updatedAtMs"] = max(ex_ts, in_ts)
        # Never wipe a COMPLETED cycle via delete tombstone
        merged_status = str(merged_payload.get("status") or "").strip().upper()
        merged_rank = _WATCH_CYCLE_STATUS_RANK.get(merged_status, 0)
        merged_env["deleted"] = False if max(ex_rank, merged_rank) >= 3 else bool(incoming.get("deleted") if in_ts >= ex_ts else existing.get("deleted"))
        if merged_env == existing:
            return False, existing
        return True, merged_env

    if etype == "movie_watch_history":
        ex_payload = existing.get("payload") if isinstance(existing.get("payload"), dict) else {}
        in_payload = incoming.get("payload") if isinstance(incoming.get("payload"), dict) else {}
        ex_rw = _safe_nonneg_int(ex_payload.get("verifiedRewatchCount"))
        in_rw = _safe_nonneg_int(in_payload.get("verifiedRewatchCount"))
        max_rw = max(v for v in (ex_rw, in_rw) if v is not None) if (ex_rw is not None or in_rw is not None) else None

        if ex_ts > in_ts:
            if max_rw is not None and (ex_rw is None or max_rw > ex_rw):
                merged_env = dict(existing)
                merged_payload = dict(ex_payload)
                merged_payload["verifiedRewatchCount"] = max_rw
                merged_env["payload"] = merged_payload
                return True, merged_env
            return False, existing

        merged_env = dict(incoming)
        if max_rw is not None:
            merged_payload = dict(in_payload)
            merged_payload["verifiedRewatchCount"] = max_rw
            merged_env["payload"] = merged_payload
        return True, merged_env

    if ex_ts > in_ts:
        return False, existing
    return True, dict(incoming)


def _envelope_from_dict(data: Dict[str, Any]) -> SyncEntityEnvelope:
    try:
        return SyncEntityEnvelope.model_validate(data)
    except Exception:
        if data.get("entityType") == "movie_watch_cycle":
            return SyncEntityEnvelope.model_construct(
                entityType=data.get("entityType"),
                entityId=str(data.get("entityId") or ""),
                updatedAtMs=int(data.get("updatedAtMs") or 0),
                deleted=bool(data.get("deleted", False)),
                payload=dict(data.get("payload")) if isinstance(data.get("payload"), dict) else {},
            )
        raise


class EiRepositoryProtocol(Protocol):
    def get_profile(self, scope_key: str) -> Optional[CloudUserProfile]: ...
    def save_profile(self, scope_key: str, profile: CloudUserProfile) -> CloudUserProfile: ...
    def ingest_signals(self, scope_key: str, events: List[EiSignalEvent]) -> Tuple[int, int, List[EiSignalEvent]]: ...
    def list_recent_signals(self, scope_key: str, limit: int = 120) -> List[EiSignalEvent]: ...
    def get_media_profile(self, media_key: str) -> Optional[MediaContentProfileV2]: ...
    def get_media_profiles_batch(self, media_keys: Sequence[str]) -> Dict[str, MediaContentProfileV2]: ...
    def save_media_profile(self, profile: MediaContentProfileV2) -> MediaContentProfileV2: ...
    def upsert_sync_items(self, scope_key: str, items: List[SyncEntityEnvelope], operation_id: str = "") -> Tuple[int, int]: ...
    def pull_sync_items(self, scope_key: str, since_ms: int = 0, limit: int = 400) -> Tuple[List[SyncEntityEnvelope], int, bool]: ...
    def pull_sync_items_paginated(self, scope_key: str, since_ms: int = 0, limit: int = 400, cursor_token: Optional[str] = None) -> Tuple[List[SyncEntityEnvelope], int, bool, Optional[str]]: ...
    def link_guest_to_account(self, guest_scope_key: str, account_scope_key: str) -> Dict[str, int]: ...
    def delete_scope_data(self, scope_key: str) -> bool: ...
    def get_operational_stats(self) -> Dict[str, Any]: ...


class InMemoryEiRepository:
    """Thread-safe deterministic in-memory EI 2.0 store for testing and offline dev environments."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._profiles: Dict[str, CloudUserProfile] = {}
        self._signals: Dict[str, Dict[str, EiSignalEvent]] = {}
        self._media_profiles: Dict[str, MediaContentProfileV2] = {}
        self._sync_items: Dict[str, Dict[str, SyncEntityEnvelope]] = {}
        self._sync_cursors: Dict[str, int] = {}
        self._sync_operations: Dict[str, Dict[str, Tuple[int, int]]] = {}

    def get_profile(self, scope_key: str) -> Optional[CloudUserProfile]:
        with self._lock:
            prof = self._profiles.get(scope_key)
            return prof.model_copy(deep=True) if prof else None

    def save_profile(self, scope_key: str, profile: CloudUserProfile) -> CloudUserProfile:
        with self._lock:
            stored = profile.model_copy(deep=True)
            stored.scopeKey = scope_key
            self._profiles[scope_key] = stored
            return stored.model_copy(deep=True)

    def ingest_signals(self, scope_key: str, events: List[EiSignalEvent]) -> Tuple[int, int, List[EiSignalEvent]]:
        accepted = 0
        deduped = 0
        newly_accepted: List[EiSignalEvent] = []
        with self._lock:
            bucket = self._signals.setdefault(scope_key, {})
            for ev in events:
                if ev.eventId in bucket:
                    deduped += 1
                    continue
                bucket[ev.eventId] = ev.model_copy(deep=True)
                newly_accepted.append(ev.model_copy(deep=True))
                accepted += 1
            # Keep bounded recent window per user
            if len(bucket) > 1000:
                sorted_ids = sorted(bucket.keys(), key=lambda k: bucket[k].createdAtMs)
                for old_id in sorted_ids[:-1000]:
                    bucket.pop(old_id, None)
        return accepted, deduped, newly_accepted

    def list_recent_signals(self, scope_key: str, limit: int = 120) -> List[EiSignalEvent]:
        with self._lock:
            bucket = self._signals.get(scope_key, {})
            items = sorted(bucket.values(), key=lambda e: e.createdAtMs, reverse=True)
            return [item.model_copy(deep=True) for item in items[:limit]]

    def get_media_profile(self, media_key: str) -> Optional[MediaContentProfileV2]:
        with self._lock:
            prof = self._media_profiles.get(media_key)
            return prof.model_copy(deep=True) if prof else None

    def get_media_profiles_batch(self, media_keys: Sequence[str]) -> Dict[str, MediaContentProfileV2]:
        out: Dict[str, MediaContentProfileV2] = {}
        with self._lock:
            for mk in media_keys:
                clean = (mk or "").strip()
                if not clean or clean in out:
                    continue
                prof = self._media_profiles.get(clean)
                if prof is not None:
                    out[clean] = prof.model_copy(deep=True)
        return out

    def save_media_profile(self, profile: MediaContentProfileV2) -> MediaContentProfileV2:
        with self._lock:
            stored = profile.model_copy(deep=True)
            self._media_profiles[stored.mediaKey] = stored
            return stored.model_copy(deep=True)

    def upsert_sync_items(
        self,
        scope_key: str,
        items: List[SyncEntityEnvelope],
        operation_id: str = "",
    ) -> Tuple[int, int]:
        op_id = (operation_id or "").strip()
        applied = 0
        now_ms = _utc_now_ms()
        with self._lock:
            if op_id:
                op_bucket = self._sync_operations.setdefault(scope_key, {})
                if op_id in op_bucket:
                    return op_bucket[op_id]
            bucket = self._sync_items.setdefault(scope_key, {})
            max_ts = max(self._sync_cursors.get(scope_key, 0), now_ms)
            for item in items:
                key = f"{item.entityType}:{item.entityId}"
                existing = bucket.get(key)
                ex_dict = existing.model_dump(mode="json") if existing is not None else None
                in_dict = item.model_dump(mode="json")
                should_write, merged_dict = _merge_sync_entity_dicts(ex_dict, in_dict)
                if not should_write:
                    continue
                normalized = _envelope_from_dict(merged_dict)
                bucket[key] = normalized
                applied += 1
                if normalized.updatedAtMs > max_ts:
                    max_ts = normalized.updatedAtMs
            self._sync_cursors[scope_key] = max_ts
            if op_id:
                op_bucket = self._sync_operations.setdefault(scope_key, {})
                op_bucket[op_id] = (applied, max_ts)
                if len(op_bucket) > 250:
                    oldest_key = next(iter(op_bucket))
                    op_bucket.pop(oldest_key, None)
        return applied, max_ts

    def pull_sync_items(
        self,
        scope_key: str,
        since_ms: int = 0,
        limit: int = 400,
    ) -> Tuple[List[SyncEntityEnvelope], int, bool]:
        sliced, cursor, has_more, _ = self.pull_sync_items_paginated(
            scope_key=scope_key,
            since_ms=since_ms,
            limit=limit,
            cursor_token=None,
        )
        return sliced, cursor, has_more

    def pull_sync_items_paginated(
        self,
        scope_key: str,
        since_ms: int = 0,
        limit: int = 400,
        cursor_token: Optional[str] = None,
    ) -> Tuple[List[SyncEntityEnvelope], int, bool, Optional[str]]:
        clean_limit = max(1, min(int(limit), 500))
        decoded = _decode_sync_cursor(cursor_token)
        with self._lock:
            bucket = self._sync_items.get(scope_key, {})
            matched: List[Tuple[Tuple[int, str], SyncEntityEnvelope]] = []
            for item in bucket.values():
                key = f"{item.entityType}:{item.entityId}"
                pos = (item.updatedAtMs, key)
                if decoded is not None:
                    if pos > decoded:
                        matched.append((pos, item.model_copy(deep=True)))
                elif item.updatedAtMs > since_ms:
                    matched.append((pos, item.model_copy(deep=True)))
            matched.sort(key=lambda pair: pair[0])
            has_more = len(matched) > clean_limit
            sliced = [pair[1] for pair in matched[:clean_limit]]
            base_ts = max(since_ms, decoded[0]) if decoded is not None else since_ms
            cursor = max([base_ts] + [i.updatedAtMs for i in sliced])
            next_token: Optional[str] = None
            if has_more and sliced:
                last = sliced[-1]
                next_token = _encode_sync_cursor(last.updatedAtMs, f"{last.entityType}:{last.entityId}")
            return sliced, cursor, has_more, next_token

    def link_guest_to_account(self, guest_scope_key: str, account_scope_key: str) -> Dict[str, int]:
        with self._lock:
            moved_signals = 0
            guest_sigs = self._signals.get(guest_scope_key, {})
            if guest_sigs:
                acc_sigs = self._signals.setdefault(account_scope_key, {})
                for eid, ev in guest_sigs.items():
                    if eid not in acc_sigs:
                        acc_sigs[eid] = ev.model_copy(deep=True)
                        moved_signals += 1

            moved_items = 0
            guest_sync = self._sync_items.get(guest_scope_key, {})
            if guest_sync:
                acc_sync = self._sync_items.setdefault(account_scope_key, {})
                for key, item in guest_sync.items():
                    existing = acc_sync.get(key)
                    ex_dict = existing.model_dump(mode="json") if existing is not None else None
                    should_write, merged_dict = _merge_sync_entity_dicts(ex_dict, item.model_dump(mode="json"))
                    if should_write:
                        acc_sync[key] = _envelope_from_dict(merged_dict)
                        moved_items += 1

            self._sync_cursors[account_scope_key] = max(
                self._sync_cursors.get(account_scope_key, 0),
                self._sync_cursors.get(guest_scope_key, 0),
                _utc_now_ms(),
            )
            return {"movedSignals": moved_signals, "movedSyncItems": moved_items}

    def delete_scope_data(self, scope_key: str) -> bool:
        with self._lock:
            had_any = (
                scope_key in self._profiles
                or scope_key in self._signals
                or scope_key in self._sync_items
                or scope_key in self._sync_operations
            )
            self._profiles.pop(scope_key, None)
            self._signals.pop(scope_key, None)
            self._sync_items.pop(scope_key, None)
            self._sync_cursors.pop(scope_key, None)
            self._sync_operations.pop(scope_key, None)
            return had_any

    def get_operational_stats(self) -> Dict[str, Any]:
        with self._lock:
            cloud_enriched_media = sum(
                1 for p in self._media_profiles.values() if "gemini" in (p.enrichedBy or "").lower() or "hybrid" in (p.enrichedBy or "").lower()
            )
            return {
                "storageBackend": "in_memory",
                "profileCount": len(self._profiles),
                "mediaProfileCount": len(self._media_profiles),
                "cloudEnrichedMediaCount": cloud_enriched_media,
                "signalScopes": len(self._signals),
                "syncScopes": len(self._sync_items),
            }


class FirestoreEiRepository:
    """
    Firestore-backed EI 2.0 store with explicit fail-closed persistence when active or required.

    Note: In-memory TTL and negative caches below are strictly instance-local to the active Python
    process/Vercel serverless worker and do not provide project-wide cross-instance deduplication.
    """

    _PROFILE_CACHE_TTL_SEC = 60.0
    _SIGNALS_CACHE_TTL_SEC = 45.0
    _MEDIA_HIT_TTL_SEC = 900.0
    _MEDIA_MISS_TTL_SEC = 600.0
    _MAX_PROFILE_CACHE_ENTRIES = 2048
    _MAX_MEDIA_MISS_ENTRIES = 4096
    _MAX_SEEN_SIGNALS_PER_SCOPE = 1024

    def __init__(
        self,
        collection_prefix: Optional[str] = None,
        db_override: Optional[Any] = None,
    ) -> None:
        self._prefix = (
            collection_prefix
            or os.environ.get("LATERBOX_FIRESTORE_COLLECTION_PREFIX", "laterbox").strip()
            or "laterbox"
        )
        self._database_id = os.environ.get("LATERBOX_FIRESTORE_DATABASE_ID", "").strip()
        self._db_override = db_override
        self._lock = threading.Lock()
        self._client: Any = None
        self._last_error: Optional[str] = None
        self._fallback = InMemoryEiRepository()
        self._cache_lock = threading.Lock()
        self._profile_cache: Dict[str, Tuple[Optional[CloudUserProfile], float]] = {}
        self._recent_signals_cache: Dict[Tuple[str, int], Tuple[List[EiSignalEvent], float]] = {}
        self._media_hit_until: Dict[str, float] = {}
        self._media_miss_until: Dict[str, float] = {}
        self._seen_signals_by_scope: Dict[str, Set[str]] = {}

    def _invalidate_scope_caches(self, scope_key: str, *, clear_seen_signals: bool = False) -> None:
        with self._cache_lock:
            self._profile_cache.pop(scope_key, None)
            stale_sig_keys = [k for k in self._recent_signals_cache if k[0] == scope_key]
            for k in stale_sig_keys:
                self._recent_signals_cache.pop(k, None)
            if clear_seen_signals:
                self._seen_signals_by_scope.pop(scope_key, None)

    def _invalidate_signal_caches(self, scope_key: str) -> None:
        with self._cache_lock:
            stale_sig_keys = [k for k in self._recent_signals_cache if k[0] == scope_key]
            for k in stale_sig_keys:
                self._recent_signals_cache.pop(k, None)

    @staticmethod
    def _configure_rest_transport(client: Any) -> Any:
        mode = os.environ.get("LATERBOX_FIRESTORE_TRANSPORT", "rest").strip().lower()
        if mode == "grpc":
            return client
        firestore_v1, gapic_client, fs_rest = _get_firestore_v1_modules()
        if (
            firestore_v1 is None
            or gapic_client is None
            or fs_rest is None
            or not isinstance(client, firestore_v1.Client)
        ):
            return client
        try:
            credentials = getattr(client, "_credentials", None)
            target = getattr(client, "_target", None)
            if credentials is None or not target:
                return client
            transport = fs_rest.FirestoreRestTransport(
                host=target,
                credentials=credentials,
            )
            if hasattr(transport._session, "mount"):
                try:
                    from requests.adapters import HTTPAdapter

                    adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
                    transport._session.mount("https://", adapter)
                    transport._session.mount("http://", adapter)
                except Exception:
                    pass
            orig_request = transport._session.request

            def _bounded_request(method: str, url: str, **kwargs: Any) -> Any:
                req_timeout = kwargs.get("timeout")
                try:
                    numeric_timeout = float(req_timeout) if req_timeout is not None else None
                except (TypeError, ValueError):
                    numeric_timeout = None
                if numeric_timeout is None or numeric_timeout > _FIRESTORE_RPC_TIMEOUT_SEC:
                    kwargs["timeout"] = _FIRESTORE_RPC_TIMEOUT_SEC
                return orig_request(method, url, **kwargs)

            transport._session.request = _bounded_request
            client._transport = transport
            client._firestore_api_internal = gapic_client.FirestoreClient(  # type: ignore[attr-defined]
                transport=transport,
                client_options=getattr(client, "_client_options", None),
            )
            wrapped_methods = getattr(transport, "_wrapped_methods", None)
            if isinstance(wrapped_methods, dict):
                max_deadline = _FIRESTORE_RPC_TIMEOUT_SEC + 2.0
                for wrapped in wrapped_methods.values():
                    cur_timeout = getattr(wrapped, "_timeout", None)
                    if isinstance(cur_timeout, (int, float)) and cur_timeout > _FIRESTORE_RPC_TIMEOUT_SEC:
                        wrapped._timeout = _FIRESTORE_RPC_TIMEOUT_SEC
                    retry_obj = getattr(wrapped, "_retry", None)
                    if retry_obj is not None and hasattr(retry_obj, "with_deadline"):
                        cur_deadline = getattr(retry_obj, "_deadline", None)
                        if cur_deadline is None or (isinstance(cur_deadline, (int, float)) and cur_deadline > max_deadline):
                            retry_obj = retry_obj.with_deadline(max_deadline)
                        if hasattr(retry_obj, "with_delay"):
                            cur_max = getattr(retry_obj, "_maximum", None)
                            if isinstance(cur_max, (int, float)) and cur_max > 2.0:
                                retry_obj = retry_obj.with_delay(maximum=2.0)
                        wrapped._retry = retry_obj
        except Exception as exc:
            logger.warning("Falling back to default Firestore transport: %s", type(exc).__name__)
        return client

    def _reset_client(self) -> None:
        if self._db_override is not None:
            return
        with self._lock:
            self._client = None

    def _record_and_raise(self, op_name: str, exc: Exception) -> None:
        self._last_error = f"{op_name}:{type(exc).__name__}"
        logger.error("Firestore %s failed: %s", op_name, type(exc).__name__)
        self._reset_client()
        raise EiPersistenceError(f"Firestore {op_name} failed ({type(exc).__name__})") from exc

    def _get_client(self) -> Optional[Any]:
        if self._db_override is not None:
            return self._db_override
        from storage.sqlite_firestore import get_sqlite_firestore_client, is_sqlite_backend_enabled

        if is_sqlite_backend_enabled():
            with self._lock:
                if self._client is None:
                    self._client = get_sqlite_firestore_client()
                self._last_error = None
                return self._client
        with self._lock:
            if self._client is not None:
                return self._client
            try:
                app = get_firebase_app()
            except Exception as exc:
                self._last_error = f"firebase_app:{type(exc).__name__}"
                return None
            fb_fs = _get_fb_firestore()
            if fb_fs is None or app is None:
                self._last_error = "firestore_sdk_unavailable"
                return None
            try:
                transport = os.environ.get("LATERBOX_FIRESTORE_TRANSPORT", "rest").strip().lower()
                if transport == "grpc":
                    if self._database_id:
                        self._client = fb_fs.client(app=app, database_id=self._database_id)
                    else:
                        self._client = fb_fs.client(app=app)
                else:
                    firestore_v1, _, _ = _get_firestore_v1_modules()
                    if firestore_v1 is None:
                        self._last_error = "firestore_v1_unavailable"
                        return None
                    creds = app.credential.get_credential()
                    project = app.project_id
                    db = self._database_id or "(default)"
                    rest_client = firestore_v1.Client(project=project, credentials=creds, database=db)
                    self._client = self._configure_rest_transport(rest_client)
                self._last_error = None
            except Exception as exc:
                self._last_error = f"client_init:{type(exc).__name__}"
                logger.warning("Firestore EI client unavailable: %s", type(exc).__name__)
                self._client = None
            return self._client

    def _require_db_or_fallback(self) -> Optional[Any]:
        db = self._get_client()
        if db is not None:
            return db
        if _requires_persistent_storage():
            raise EiPersistenceError("Persistent Firestore storage is required for EI 2.0 in this environment.")
        return None

    def _profiles_col(self, db: Any):
        return db.collection(f"{self._prefix}_ei_profiles")

    def _signals_col(self, db: Any, scope_key: str):
        return db.collection(f"{self._prefix}_ei_profiles").document(_safe_doc_id(scope_key)).collection("signals")

    def _sync_items_col(self, db: Any, scope_key: str):
        return db.collection(f"{self._prefix}_ei_profiles").document(_safe_doc_id(scope_key)).collection("sync_items")

    def _sync_ops_col(self, db: Any, scope_key: str):
        return db.collection(f"{self._prefix}_ei_profiles").document(_safe_doc_id(scope_key)).collection("sync_ops")

    def _media_col(self, db: Any):
        return db.collection(f"{self._prefix}_ei_media_profiles")

    @staticmethod
    def _batch_get(db: Any, refs: List[Any]) -> List[Any]:
        return _batch_get_docs(db, refs)

    @staticmethod
    def _batch_set(db: Any, writes: List[Tuple[Any, Dict[str, Any], bool]]) -> None:
        _batch_set_docs(db, writes)

    @staticmethod
    def _batch_delete_refs(db: Any, refs: List[Any]) -> None:
        _batch_delete_docs(db, refs)

    def get_profile(self, scope_key: str) -> Optional[CloudUserProfile]:
        db = self._require_db_or_fallback()
        if db is None:
            return self._fallback.get_profile(scope_key)
        now = time.monotonic()
        with self._cache_lock:
            cached = self._profile_cache.get(scope_key)
            if cached is not None:
                cached_prof, exp = cached
                if now < exp:
                    return cached_prof.model_copy(deep=True) if cached_prof is not None else None
                self._profile_cache.pop(scope_key, None)
        try:
            snap = self._profiles_col(db).document(_safe_doc_id(scope_key)).get()
            if not getattr(snap, "exists", False):
                with self._cache_lock:
                    if len(self._profile_cache) >= self._MAX_PROFILE_CACHE_ENTRIES:
                        self._profile_cache.clear()
                    self._profile_cache[scope_key] = (None, time.monotonic() + self._PROFILE_CACHE_TTL_SEC)
                self._last_error = None
                return None
            data = snap.to_dict() or {}
            if isinstance(data.get("profile"), dict):
                profile_dict = data["profile"]
            elif "profileVersion" in data or "schemaVersion" in data:
                profile_dict = data
            else:
                with self._cache_lock:
                    if len(self._profile_cache) >= self._MAX_PROFILE_CACHE_ENTRIES:
                        self._profile_cache.clear()
                    self._profile_cache[scope_key] = (None, time.monotonic() + self._PROFILE_CACHE_TTL_SEC)
                self._last_error = None
                return None
            prof = CloudUserProfile.model_validate(profile_dict)
            if not prof.scopeKey:
                prof.scopeKey = scope_key
            self._fallback.save_profile(scope_key, prof)
            with self._cache_lock:
                if len(self._profile_cache) >= self._MAX_PROFILE_CACHE_ENTRIES:
                    self._profile_cache.clear()
                self._profile_cache[scope_key] = (prof.model_copy(deep=True), time.monotonic() + self._PROFILE_CACHE_TTL_SEC)
            self._last_error = None
            return prof
        except Exception as exc:
            self._record_and_raise("get_profile", exc)

    def save_profile(self, scope_key: str, profile: CloudUserProfile) -> CloudUserProfile:
        from firestore_telemetry import record_firestore_op

        db = self._require_db_or_fallback()
        if db is None:
            return self._fallback.save_profile(scope_key, profile)
        stored = profile.model_copy(deep=True)
        stored.scopeKey = scope_key
        new_dump = stored.model_dump(mode="json")
        with self._cache_lock:
            cached_entry = self._profile_cache.get(scope_key)
            if (
                cached_entry is not None
                and cached_entry[0] is not None
                and time.monotonic() < cached_entry[1]
                and cached_entry[0].model_dump(mode="json") == new_dump
            ):
                self._profile_cache[scope_key] = (stored.model_copy(deep=True), time.monotonic() + self._PROFILE_CACHE_TTL_SEC)
                return self._fallback.save_profile(scope_key, stored)
        try:
            doc_ref = self._profiles_col(db).document(_safe_doc_id(scope_key))
            doc_ref.set(
                {
                    "scopeKey": scope_key,
                    "updatedAtMs": stored.updatedAtMs,
                    "profileVersion": stored.profileVersion,
                    "profile": new_dump,
                },
                merge=True,
            )
            record_firestore_op(repository="ei_v2", collection="profiles", op_type="write", count=1)
            with self._cache_lock:
                if len(self._profile_cache) >= self._MAX_PROFILE_CACHE_ENTRIES:
                    self._profile_cache.clear()
                self._profile_cache[scope_key] = (stored.model_copy(deep=True), time.monotonic() + self._PROFILE_CACHE_TTL_SEC)
            self._last_error = None
        except Exception as exc:
            self._record_and_raise("save_profile", exc)
        return self._fallback.save_profile(scope_key, stored)

    def ingest_signals(self, scope_key: str, events: List[EiSignalEvent]) -> Tuple[int, int, List[EiSignalEvent]]:
        db = self._require_db_or_fallback()
        if db is None:
            return self._fallback.ingest_signals(scope_key, events)
        if not events:
            return 0, 0, []

        # Deduplicate duplicate eventIds within the incoming batch and against locally committed signals.
        unique_events: List[EiSignalEvent] = []
        seen_ids: Set[str] = set()
        batch_dupes = 0
        with self._cache_lock:
            seen_remote = set(self._seen_signals_by_scope.get(scope_key, ()))
        for ev in events:
            if ev.eventId in seen_ids or ev.eventId in seen_remote:
                batch_dupes += 1
                continue
            seen_ids.add(ev.eventId)
            unique_events.append(ev)

        if not unique_events:
            self._last_error = None
            return 0, batch_dupes, []

        col = self._signals_col(db, scope_key)
        try:
            refs = [col.document(_safe_doc_id(ev.eventId)) for ev in unique_events]
            snaps = self._batch_get(db, refs)
            existing_ids: Set[str] = {
                getattr(snap, "id", "")
                for snap in snaps
                if getattr(snap, "exists", False)
            }
            writes: List[Tuple[Any, Dict[str, Any], bool]] = []
            fs_newly: List[EiSignalEvent] = []
            fs_deduped = batch_dupes
            for ev, ref in zip(unique_events, refs):
                doc_id = _safe_doc_id(ev.eventId)
                if doc_id in existing_ids:
                    fs_deduped += 1
                    continue
                writes.append((ref, ev.model_dump(mode="json"), False))
                fs_newly.append(ev.model_copy(deep=True))
            self._batch_set(db, writes)
            with self._cache_lock:
                bucket = self._seen_signals_by_scope.setdefault(scope_key, set())
                for ev in unique_events:
                    bucket.add(ev.eventId)
                if len(bucket) > self._MAX_SEEN_SIGNALS_PER_SCOPE:
                    self._seen_signals_by_scope[scope_key] = set(list(bucket)[-self._MAX_SEEN_SIGNALS_PER_SCOPE :])
            self._invalidate_signal_caches(scope_key)
            self._last_error = None
        except Exception as exc:
            self._record_and_raise("ingest_signals", exc)

        self._fallback.ingest_signals(scope_key, unique_events)
        return len(fs_newly), fs_deduped, fs_newly

    def list_recent_signals(self, scope_key: str, limit: int = 120) -> List[EiSignalEvent]:
        db = self._require_db_or_fallback()
        if db is None:
            return self._fallback.list_recent_signals(scope_key, limit=limit)
        now = time.monotonic()
        cache_key = (scope_key, int(limit))
        with self._cache_lock:
            cached = self._recent_signals_cache.get(cache_key)
            if cached is not None:
                items, exp = cached
                if now < exp:
                    return [e.model_copy(deep=True) for e in items]
                self._recent_signals_cache.pop(cache_key, None)
        try:
            col = self._signals_col(db, scope_key)
            fb_fs = _get_fb_firestore()
            direction = fb_fs.Query.DESCENDING if fb_fs and hasattr(fb_fs, "Query") else "DESCENDING"
            snaps = col.order_by("createdAtMs", direction=direction).limit(limit).stream()
            out: List[EiSignalEvent] = []
            for snap in snaps:
                data = snap.to_dict()
                if isinstance(data, dict):
                    out.append(EiSignalEvent.model_validate(data))
            with self._cache_lock:
                if len(self._recent_signals_cache) >= self._MAX_PROFILE_CACHE_ENTRIES:
                    self._recent_signals_cache.clear()
                self._recent_signals_cache[cache_key] = (
                    [e.model_copy(deep=True) for e in out],
                    time.monotonic() + self._SIGNALS_CACHE_TTL_SEC,
                )
            self._last_error = None
            return out
        except Exception as exc:
            self._record_and_raise("list_recent_signals", exc)

    def _record_media_cache_locked(self, keys: Sequence[str], *, hit: bool) -> None:
        if not keys:
            return
        ttl = self._MEDIA_HIT_TTL_SEC if hit else self._MEDIA_MISS_TTL_SEC
        target = self._media_hit_until if hit else self._media_miss_until
        other = self._media_miss_until if hit else self._media_hit_until
        exp = time.monotonic() + ttl
        if len(target) + len(keys) > self._MAX_MEDIA_MISS_ENTRIES:
            target.clear()
        for k in keys:
            if k:
                target[k] = exp
                other.pop(k, None)

    def get_media_profile(self, media_key: str) -> Optional[MediaContentProfileV2]:
        clean = (media_key or "").strip()
        now = time.monotonic()
        with self._cache_lock:
            hit_exp = self._media_hit_until.get(clean)
            miss_exp = self._media_miss_until.get(clean)
        if hit_exp is not None and now < hit_exp:
            cached = self._fallback.get_media_profile(clean or media_key)
            if cached is not None:
                return cached
        if miss_exp is not None:
            if now < miss_exp:
                return None
            with self._cache_lock:
                self._media_miss_until.pop(clean, None)
        db = self._require_db_or_fallback()
        if db is None:
            return self._fallback.get_media_profile(media_key)
        try:
            snap = self._media_col(db).document(_safe_doc_id(media_key)).get()
            if not getattr(snap, "exists", False):
                with self._cache_lock:
                    self._record_media_cache_locked([clean], hit=False)
                return None
            data = snap.to_dict()
            if isinstance(data, dict):
                prof = MediaContentProfileV2.model_validate(data)
                self._fallback.save_media_profile(prof)
                with self._cache_lock:
                    self._record_media_cache_locked([prof.mediaKey], hit=True)
                self._last_error = None
                return prof
            return None
        except Exception as exc:
            if _requires_persistent_storage():
                self._record_and_raise("get_media_profile", exc)
            logger.warning("Firestore get_media_profile error: %s", type(exc).__name__)
            return None

    def get_media_profiles_batch(self, media_keys: Sequence[str]) -> Dict[str, MediaContentProfileV2]:
        out: Dict[str, MediaContentProfileV2] = {}
        missing_keys: List[str] = []
        seen: Set[str] = set()
        now = time.monotonic()
        for mk in media_keys:
            clean = (mk or "").strip()
            if not clean or clean in seen:
                continue
            seen.add(clean)
            with self._cache_lock:
                hit_exp = self._media_hit_until.get(clean)
                miss_exp = self._media_miss_until.get(clean)
            cached = self._fallback.get_media_profile(clean) if (hit_exp is not None and now < hit_exp) else None
            if cached is not None:
                out[clean] = cached
            else:
                if miss_exp is not None:
                    if now < miss_exp:
                        continue
                    with self._cache_lock:
                        self._media_miss_until.pop(clean, None)
                missing_keys.append(clean)

        if not missing_keys:
            return out

        db = self._require_db_or_fallback()
        if db is None:
            return self._fallback.get_media_profiles_batch(missing_keys) | out

        media_col = self._media_col(db)
        try:
            refs = [media_col.document(_safe_doc_id(k)) for k in missing_keys]
            id_to_key = {_safe_doc_id(k): k for k in missing_keys}
            found_keys: List[str] = []
            for snap in self._batch_get(db, refs):
                if not getattr(snap, "exists", False):
                    continue
                data = snap.to_dict()
                if not isinstance(data, dict):
                    continue
                prof = MediaContentProfileV2.model_validate(data)
                key = prof.mediaKey or id_to_key.get(getattr(snap, "id", ""), "")
                if key:
                    out[key] = prof
                    found_keys.append(key)
                self._fallback.save_media_profile(prof)
            found_set = set(found_keys)
            missed = [k for k in missing_keys if k not in found_set]
            with self._cache_lock:
                self._record_media_cache_locked(found_keys, hit=True)
                self._record_media_cache_locked(missed, hit=False)
            self._last_error = None
        except Exception as exc:
            if _requires_persistent_storage():
                self._record_and_raise("get_media_profiles_batch", exc)
            logger.warning("Firestore get_media_profiles_batch error: %s", type(exc).__name__)
        return out

    def save_media_profile(self, profile: MediaContentProfileV2) -> MediaContentProfileV2:
        db = self._require_db_or_fallback()
        if db is None:
            return self._fallback.save_media_profile(profile)
        stored = profile.model_copy(deep=True)
        from firestore_telemetry import get_firestore_quota_retry_after
        from storage.sqlite_firestore import is_sqlite_backend_enabled

        if not is_sqlite_backend_enabled() and get_firestore_quota_retry_after(record_short_circuit=True) > 0:
            with self._cache_lock:
                self._record_media_cache_locked([stored.mediaKey], hit=True)
            return self._fallback.save_media_profile(stored)
        try:
            self._media_col(db).document(_safe_doc_id(stored.mediaKey)).set(stored.model_dump(mode="json"))
            with self._cache_lock:
                self._record_media_cache_locked([stored.mediaKey], hit=True)
            self._last_error = None
        except Exception as exc:
            self._record_and_raise("save_media_profile", exc)
        return self._fallback.save_media_profile(stored)

    def upsert_sync_items(
        self,
        scope_key: str,
        items: List[SyncEntityEnvelope],
        operation_id: str = "",
    ) -> Tuple[int, int]:
        db = self._require_db_or_fallback()
        if db is None:
            return self._fallback.upsert_sync_items(scope_key, items, operation_id=operation_id)

        op_id = (operation_id or "").strip()
        col = self._sync_items_col(db, scope_key)
        now_ms = _utc_now_ms()
        try:
            op_ref = self._sync_ops_col(db, scope_key).document(_safe_doc_id(op_id)) if op_id else None
            if op_ref is not None:
                op_snap = op_ref.get()
                if getattr(op_snap, "exists", False):
                    op_data = op_snap.to_dict() or {}
                    cached_applied = int(op_data.get("applied") or 0)
                    cached_cursor = int(op_data.get("cursorMs") or now_ms)
                    self._last_error = None
                    return cached_applied, cached_cursor

            # Merge identical entity keys within the incoming batch monotonically.
            deduped: Dict[str, Dict[str, Any]] = {}
            for item in items:
                ekey = f"{item.entityType}:{item.entityId}"
                in_dict = item.model_dump(mode="json")
                prev = deduped.get(ekey)
                if prev is None:
                    deduped[ekey] = in_dict
                else:
                    changed, merged = _merge_sync_entity_dicts(prev, in_dict)
                    if changed:
                        deduped[ekey] = merged

            ordered_items = list(deduped.items())
            refs = [col.document(_safe_doc_id(ekey)) for ekey, _ in ordered_items]
            existing_snaps = self._batch_get(db, refs)
            existing_by_doc: Dict[str, Dict[str, Any]] = {}
            for ref, snap in zip(refs, existing_snaps):
                if getattr(snap, "exists", False):
                    doc_data = snap.to_dict() or {}
                    existing_by_doc[getattr(ref, "id", "")] = doc_data

            max_ts = now_ms
            writes: List[Tuple[Any, Dict[str, Any], bool]] = []
            for (ekey, item_dict), ref in zip(ordered_items, refs):
                doc_id = _safe_doc_id(ekey)
                existing_doc = existing_by_doc.get(doc_id)
                should_write, merged_payload = _merge_sync_entity_dicts(existing_doc, item_dict)
                if not should_write:
                    continue
                merged_payload["entityKey"] = ekey
                writes.append((ref, merged_payload, False))
                merged_ts = int(merged_payload.get("updatedAtMs") or 0)
                if merged_ts > max_ts:
                    max_ts = merged_ts

            fs_applied = len(writes)
            profile_ref = self._profiles_col(db).document(_safe_doc_id(scope_key))
            writes.append((profile_ref, {"syncCursorMs": max_ts}, True))
            if op_ref is not None:
                writes.append(
                    (
                        op_ref,
                        {
                            "operationId": op_id,
                            "applied": fs_applied,
                            "cursorMs": max_ts,
                            "recordedAtMs": now_ms,
                        },
                        False,
                    )
                )

            self._batch_set(db, writes)
            self._invalidate_scope_caches(scope_key)
            self._last_error = None
        except Exception as exc:
            self._record_and_raise("upsert_sync_items", exc)

        self._fallback.upsert_sync_items(scope_key, items, operation_id=op_id)
        return fs_applied, max_ts

    def pull_sync_items(
        self,
        scope_key: str,
        since_ms: int = 0,
        limit: int = 400,
    ) -> Tuple[List[SyncEntityEnvelope], int, bool]:
        sliced, cursor, has_more, _ = self.pull_sync_items_paginated(
            scope_key=scope_key,
            since_ms=since_ms,
            limit=limit,
            cursor_token=None,
        )
        return sliced, cursor, has_more

    def pull_sync_items_paginated(
        self,
        scope_key: str,
        since_ms: int = 0,
        limit: int = 400,
        cursor_token: Optional[str] = None,
    ) -> Tuple[List[SyncEntityEnvelope], int, bool, Optional[str]]:
        clean_limit = max(1, min(int(limit), 500))
        decoded = _decode_sync_cursor(cursor_token)
        db = self._require_db_or_fallback()
        if db is None:
            return self._fallback.pull_sync_items_paginated(
                scope_key,
                since_ms=since_ms,
                limit=clean_limit,
                cursor_token=cursor_token,
            )

        try:
            col = self._sync_items_col(db, scope_key)

            def _parse_snaps(snaps_iter: Any) -> List[SyncEntityEnvelope]:
                out: List[SyncEntityEnvelope] = []
                for snap in snaps_iter:
                    data = snap.to_dict()
                    if isinstance(data, dict):
                        out.append(_envelope_from_dict(data))
                return out

            def _sort_key(item: SyncEntityEnvelope) -> Tuple[int, str]:
                return (item.updatedAtMs, f"{item.entityType}:{item.entityId}")

            if decoded is not None:
                cursor_ts, cursor_key = decoded
                tie_all = _parse_snaps(col.where("updatedAtMs", "==", cursor_ts).stream())
                tie_items = [
                    item for item in tie_all if f"{item.entityType}:{item.entityId}" > cursor_key
                ]
                tie_items.sort(key=_sort_key)
                if len(tie_items) > clean_limit:
                    combined = tie_items
                else:
                    needed = (clean_limit - len(tie_items)) + 1
                    gt_items = _parse_snaps(
                        col.where("updatedAtMs", ">", cursor_ts).order_by("updatedAtMs").limit(needed).stream()
                    )
                    gt_items.sort(key=_sort_key)
                    remaining_cap = clean_limit - len(tie_items)
                    if len(gt_items) > remaining_cap and remaining_cap > 0:
                        boundary_ts = gt_items[remaining_cap - 1].updatedAtMs
                        if gt_items[remaining_cap].updatedAtMs == boundary_ts:
                            boundary_all = _parse_snaps(
                                col.where("updatedAtMs", "==", boundary_ts).stream()
                            )
                            boundary_all.sort(key=_sort_key)
                            gt_items = (
                                [i for i in gt_items if i.updatedAtMs < boundary_ts]
                                + boundary_all
                                + [i for i in gt_items if i.updatedAtMs > boundary_ts]
                            )
                    combined = tie_items + gt_items
            else:
                raw_items = _parse_snaps(
                    col.where("updatedAtMs", ">", since_ms).order_by("updatedAtMs").limit(clean_limit + 1).stream()
                )
                raw_items.sort(key=_sort_key)
                if len(raw_items) > clean_limit and raw_items[clean_limit - 1].updatedAtMs == raw_items[clean_limit].updatedAtMs:
                    boundary_ts = raw_items[clean_limit - 1].updatedAtMs
                    boundary_all = _parse_snaps(col.where("updatedAtMs", "==", boundary_ts).stream())
                    boundary_all.sort(key=_sort_key)
                    combined = (
                        [i for i in raw_items if i.updatedAtMs < boundary_ts]
                        + boundary_all
                        + [i for i in raw_items if i.updatedAtMs > boundary_ts]
                    )
                else:
                    combined = raw_items

            # Guard against duplicate entity keys across boundary stitching.
            dedup_combined: List[SyncEntityEnvelope] = []
            seen_keys: Set[str] = set()
            for item in combined:
                ekey = f"{item.entityType}:{item.entityId}"
                if ekey in seen_keys:
                    continue
                seen_keys.add(ekey)
                dedup_combined.append(item)

            has_more = len(dedup_combined) > clean_limit
            sliced = dedup_combined[:clean_limit]
            base_ts = max(since_ms, decoded[0]) if decoded is not None else since_ms
            cursor = max([base_ts] + [i.updatedAtMs for i in sliced])
            next_token: Optional[str] = None
            if has_more and sliced:
                last = sliced[-1]
                next_token = _encode_sync_cursor(last.updatedAtMs, f"{last.entityType}:{last.entityId}")
            self._last_error = None
            return sliced, cursor, has_more, next_token
        except Exception as exc:
            self._record_and_raise("pull_sync_items", exc)

    def link_guest_to_account(self, guest_scope_key: str, account_scope_key: str) -> Dict[str, int]:
        db = self._require_db_or_fallback()
        if db is None:
            return self._fallback.link_guest_to_account(guest_scope_key, account_scope_key)

        try:
            moved_signals = 0
            sig_col = self._signals_col(db, guest_scope_key)
            all_sigs: List[EiSignalEvent] = []
            last_snap: Any = None
            page_guard = 0
            while page_guard < 250:
                page_guard += 1
                query = sig_col.order_by("createdAtMs")
                if last_snap is not None and hasattr(query, "start_after"):
                    query = query.start_after(last_snap)
                snaps = list(query.limit(400).stream())
                if not snaps:
                    break
                for snap in snaps:
                    data = snap.to_dict()
                    if isinstance(data, dict):
                        all_sigs.append(EiSignalEvent.model_validate(data))
                if len(snaps) < 400 or not hasattr(query, "start_after"):
                    break
                last_snap = snaps[-1]

            for idx in range(0, len(all_sigs), 200):
                acc, _, _ = self.ingest_signals(account_scope_key, all_sigs[idx : idx + 200])
                moved_signals += acc

            moved_items = 0
            token: Optional[str] = None
            since_ms = 0
            sync_page_guard = 0
            while sync_page_guard < 250:
                sync_page_guard += 1
                items, next_since, has_more, next_token = self.pull_sync_items_paginated(
                    guest_scope_key,
                    since_ms=since_ms,
                    limit=400,
                    cursor_token=token,
                )
                if items:
                    app_cnt, _ = self.upsert_sync_items(account_scope_key, items)
                    moved_items += app_cnt
                if not has_more:
                    break
                if next_token and next_token != token:
                    token = next_token
                elif next_since > since_ms:
                    since_ms = next_since
                    token = None
                else:
                    break

            self._fallback.link_guest_to_account(guest_scope_key, account_scope_key)
            self._invalidate_scope_caches(guest_scope_key, clear_seen_signals=True)
            self._invalidate_scope_caches(account_scope_key, clear_seen_signals=True)
            self._last_error = None
            return {"movedSignals": moved_signals, "movedSyncItems": moved_items}
        except EiPersistenceError:
            raise
        except Exception as exc:
            self._record_and_raise("link_guest_to_account", exc)

    def delete_scope_data(self, scope_key: str) -> bool:
        had_local = self._fallback.delete_scope_data(scope_key)
        db = self._require_db_or_fallback()
        if db is None:
            return had_local
        try:
            doc_ref = self._profiles_col(db).document(_safe_doc_id(scope_key))
            had_remote = False
            for sub in ("signals", "sync_items", "sync_ops"):
                sub_col = doc_ref.collection(sub)
                loop_guard = 0
                while loop_guard < 500:
                    loop_guard += 1
                    snaps = list(sub_col.limit(400).stream())
                    if not snaps:
                        break
                    had_remote = True
                    self._batch_delete_refs(db, [snap.reference for snap in snaps])
                    if len(snaps) < 400:
                        break
            profile_snap = doc_ref.get()
            if getattr(profile_snap, "exists", False):
                had_remote = True
            doc_ref.delete()
            self._invalidate_scope_caches(scope_key, clear_seen_signals=True)
            self._last_error = None
            return had_remote or had_local
        except Exception as exc:
            self._record_and_raise("delete_scope_data", exc)

    def get_operational_stats(self) -> Dict[str, Any]:
        stats = self._fallback.get_operational_stats()
        backend = _detect_storage_backend(self._get_client())
        stats["storageBackend"] = backend
        stats["firestoreConfigured"] = backend == "firestore"
        stats["persistentStorageRequired"] = _requires_persistent_storage()
        stats["restTransportTimeoutSec"] = _FIRESTORE_RPC_TIMEOUT_SEC
        if self._last_error:
            stats["lastPersistenceError"] = self._last_error
        return stats


_repo_lock = threading.Lock()
_repo_override: Optional[EiRepositoryProtocol] = None
_default_repo: Optional[FirestoreEiRepository] = None


def get_ei_repository() -> EiRepositoryProtocol:
    global _default_repo
    with _repo_lock:
        if _repo_override is not None:
            return _repo_override
        if _default_repo is None:
            _default_repo = FirestoreEiRepository()
        return _default_repo


def set_ei_repository_for_testing(repo: Optional[EiRepositoryProtocol]) -> None:
    global _repo_override, _default_repo
    with _repo_lock:
        _repo_override = repo
        if repo is None:
            _default_repo = None
