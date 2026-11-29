"""Firestore and in-memory persistence for Experience Intelligence 2.0 profiles, signals, catalogue metadata, and sync."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Protocol, Sequence, Set, Tuple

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


def _safe_doc_id(raw: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._:-]+", "_", (raw or "").strip())
    return (clean or "unknown")[:180]


def _utc_now_ms() -> int:
    return int(time.time() * 1000)


class EiRepositoryProtocol(Protocol):
    def get_profile(self, scope_key: str) -> Optional[CloudUserProfile]: ...
    def save_profile(self, scope_key: str, profile: CloudUserProfile) -> CloudUserProfile: ...
    def ingest_signals(self, scope_key: str, events: List[EiSignalEvent]) -> Tuple[int, int, List[EiSignalEvent]]: ...
    def list_recent_signals(self, scope_key: str, limit: int = 120) -> List[EiSignalEvent]: ...
    def get_media_profile(self, media_key: str) -> Optional[MediaContentProfileV2]: ...
    def get_media_profiles_batch(self, media_keys: Sequence[str]) -> Dict[str, MediaContentProfileV2]: ...
    def save_media_profile(self, profile: MediaContentProfileV2) -> MediaContentProfileV2: ...
    def upsert_sync_items(self, scope_key: str, items: List[SyncEntityEnvelope]) -> Tuple[int, int]: ...
    def pull_sync_items(self, scope_key: str, since_ms: int = 0, limit: int = 400) -> Tuple[List[SyncEntityEnvelope], int, bool]: ...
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

    def upsert_sync_items(self, scope_key: str, items: List[SyncEntityEnvelope]) -> Tuple[int, int]:
        applied = 0
        now_ms = _utc_now_ms()
        with self._lock:
            bucket = self._sync_items.setdefault(scope_key, {})
            max_ts = max(self._sync_cursors.get(scope_key, 0), now_ms)
            for item in items:
                key = f"{item.entityType}:{item.entityId}"
                existing = bucket.get(key)
                if existing is not None and existing.updatedAtMs > item.updatedAtMs:
                    continue
                normalized = item.model_copy(deep=True)
                bucket[key] = normalized
                applied += 1
                if normalized.updatedAtMs > max_ts:
                    max_ts = normalized.updatedAtMs
            self._sync_cursors[scope_key] = max_ts
        return applied, max_ts

    def pull_sync_items(
        self,
        scope_key: str,
        since_ms: int = 0,
        limit: int = 400,
    ) -> Tuple[List[SyncEntityEnvelope], int, bool]:
        with self._lock:
            bucket = self._sync_items.get(scope_key, {})
            matched = [
                item.model_copy(deep=True)
                for item in bucket.values()
                if item.updatedAtMs > since_ms
            ]
            matched.sort(key=lambda i: i.updatedAtMs)
            has_more = len(matched) > limit
            sliced = matched[:limit]
            cursor = max([since_ms, self._sync_cursors.get(scope_key, 0)] + [i.updatedAtMs for i in sliced])
            return sliced, cursor, has_more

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
                    if existing is None or item.updatedAtMs > existing.updatedAtMs:
                        acc_sync[key] = item.model_copy(deep=True)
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
            )
            self._profiles.pop(scope_key, None)
            self._signals.pop(scope_key, None)
            self._sync_items.pop(scope_key, None)
            self._sync_cursors.pop(scope_key, None)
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
    """Firestore-backed EI 2.0 store with in-memory fallback when Firebase credentials are absent."""

    def __init__(self, collection_prefix: Optional[str] = None) -> None:
        self._prefix = (
            collection_prefix
            or os.environ.get("LATERBOX_FIRESTORE_COLLECTION_PREFIX", "laterbox").strip()
            or "laterbox"
        )
        self._database_id = os.environ.get("LATERBOX_FIRESTORE_DATABASE_ID", "").strip()
        self._lock = threading.Lock()
        self._client: Any = None
        self._fallback = InMemoryEiRepository()

    def _get_client(self) -> Optional[Any]:
        with self._lock:
            if self._client is not None:
                return self._client
            try:
                app = get_firebase_app()
            except Exception:
                return None
            fb_fs = _get_fb_firestore()
            if fb_fs is None or app is None:
                return None
            try:
                transport = os.environ.get("LATERBOX_FIRESTORE_TRANSPORT", "rest").strip().lower()
                if transport == "grpc":
                    if self._database_id:
                        self._client = fb_fs.client(app=app, database_id=self._database_id)
                    else:
                        self._client = fb_fs.client(app=app)
                else:
                    from google.cloud import firestore_v1
                    from google.cloud.firestore_v1.services.firestore import client as gapic_client
                    from google.cloud.firestore_v1.services.firestore.transports import rest as fs_rest

                    creds = app.credential.get_credential()
                    project = app.project_id
                    db = self._database_id or "(default)"
                    rest_client = firestore_v1.Client(project=project, credentials=creds, database=db)
                    rest_client._firestore_api_internal = gapic_client.FirestoreClient(  # type: ignore[attr-defined]
                        transport=fs_rest.FirestoreRestTransport(credentials=creds),
                    )
                    self._client = rest_client
            except Exception as exc:
                logger.warning("Firestore EI client unavailable, using fallback: %s", type(exc).__name__)
                self._client = None
            return self._client

    def _profiles_col(self, db: Any):
        return db.collection(f"{self._prefix}_ei_profiles")

    def _signals_col(self, db: Any, scope_key: str):
        return db.collection(f"{self._prefix}_ei_profiles").document(_safe_doc_id(scope_key)).collection("signals")

    def _sync_items_col(self, db: Any, scope_key: str):
        return db.collection(f"{self._prefix}_ei_profiles").document(_safe_doc_id(scope_key)).collection("sync_items")

    def _media_col(self, db: Any):
        return db.collection(f"{self._prefix}_ei_media_profiles")

    def get_profile(self, scope_key: str) -> Optional[CloudUserProfile]:
        db = self._get_client()
        if db is None:
            return self._fallback.get_profile(scope_key)
        try:
            snap = self._profiles_col(db).document(_safe_doc_id(scope_key)).get()
            if not getattr(snap, "exists", False):
                return None
            data = snap.to_dict() or {}
            profile_dict = data.get("profile") if isinstance(data.get("profile"), dict) else data
            return CloudUserProfile.model_validate(profile_dict)
        except Exception as exc:
            logger.warning("Firestore get_profile fallback (%s): %s", scope_key, type(exc).__name__)
            return self._fallback.get_profile(scope_key)

    def save_profile(self, scope_key: str, profile: CloudUserProfile) -> CloudUserProfile:
        saved = self._fallback.save_profile(scope_key, profile)
        db = self._get_client()
        if db is None:
            return saved
        try:
            doc_ref = self._profiles_col(db).document(_safe_doc_id(scope_key))
            doc_ref.set(
                {
                    "scopeKey": scope_key,
                    "updatedAtMs": saved.updatedAtMs,
                    "profileVersion": saved.profileVersion,
                    "profile": saved.model_dump(mode="json"),
                },
                merge=True,
            )
        except Exception as exc:
            logger.warning("Firestore save_profile error (%s): %s", scope_key, type(exc).__name__)
        return saved

    def ingest_signals(self, scope_key: str, events: List[EiSignalEvent]) -> Tuple[int, int, List[EiSignalEvent]]:
        accepted, deduped, newly = self._fallback.ingest_signals(scope_key, events)
        db = self._get_client()
        if db is None or not events:
            return accepted, deduped, newly

        fs_accepted = 0
        fs_deduped = 0
        fs_newly: List[EiSignalEvent] = []
        col = self._signals_col(db, scope_key)
        for ev in events:
            try:
                doc_ref = col.document(_safe_doc_id(ev.eventId))
                snap = doc_ref.get()
                if getattr(snap, "exists", False):
                    fs_deduped += 1
                    continue
                doc_ref.set(ev.model_dump(mode="json"))
                fs_accepted += 1
                fs_newly.append(ev)
            except Exception as exc:
                logger.warning("Firestore ingest_signals item fallback: %s", type(exc).__name__)
                if ev not in fs_newly:
                    fs_accepted += 1
                    fs_newly.append(ev)
        return fs_accepted, fs_deduped, fs_newly

    def list_recent_signals(self, scope_key: str, limit: int = 120) -> List[EiSignalEvent]:
        db = self._get_client()
        if db is None:
            return self._fallback.list_recent_signals(scope_key, limit=limit)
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
            return out or self._fallback.list_recent_signals(scope_key, limit=limit)
        except Exception as exc:
            logger.warning("Firestore list_recent_signals fallback: %s", type(exc).__name__)
            return self._fallback.list_recent_signals(scope_key, limit=limit)

    def get_media_profile(self, media_key: str) -> Optional[MediaContentProfileV2]:
        cached = self._fallback.get_media_profile(media_key)
        if cached is not None:
            return cached
        db = self._get_client()
        if db is None:
            return None
        try:
            snap = self._media_col(db).document(_safe_doc_id(media_key)).get()
            if not getattr(snap, "exists", False):
                return None
            data = snap.to_dict()
            if isinstance(data, dict):
                prof = MediaContentProfileV2.model_validate(data)
                self._fallback.save_media_profile(prof)
                return prof
        except Exception as exc:
            logger.warning("Firestore get_media_profile error: %s", type(exc).__name__)
        return None

    def get_media_profiles_batch(self, media_keys: Sequence[str]) -> Dict[str, MediaContentProfileV2]:
        out: Dict[str, MediaContentProfileV2] = {}
        missing_keys: List[str] = []
        seen: Set[str] = set()
        for mk in media_keys:
            clean = (mk or "").strip()
            if not clean or clean in seen:
                continue
            seen.add(clean)
            cached = self._fallback.get_media_profile(clean)
            if cached is not None:
                out[clean] = cached
            else:
                missing_keys.append(clean)

        if not missing_keys:
            return out

        db = self._get_client()
        if db is None:
            return out

        media_col = self._media_col(db)
        try:
            for idx in range(0, len(missing_keys), 200):
                chunk = missing_keys[idx : idx + 200]
                refs = [media_col.document(_safe_doc_id(k)) for k in chunk]
                snaps = db.get_all(refs) if hasattr(db, "get_all") else [r.get() for r in refs]
                id_to_key = {_safe_doc_id(k): k for k in chunk}
                for snap in snaps:
                    if not getattr(snap, "exists", False):
                        continue
                    data = snap.to_dict()
                    if not isinstance(data, dict):
                        continue
                    prof = MediaContentProfileV2.model_validate(data)
                    key = prof.mediaKey or id_to_key.get(getattr(snap, "id", ""), "")
                    if key:
                        out[key] = prof
                    self._fallback.save_media_profile(prof)
        except Exception as exc:
            logger.warning("Firestore get_media_profiles_batch error: %s", type(exc).__name__)
        return out

    def save_media_profile(self, profile: MediaContentProfileV2) -> MediaContentProfileV2:
        saved = self._fallback.save_media_profile(profile)
        db = self._get_client()
        if db is None:
            return saved
        try:
            self._media_col(db).document(_safe_doc_id(saved.mediaKey)).set(saved.model_dump(mode="json"))
        except Exception as exc:
            logger.warning("Firestore save_media_profile error: %s", type(exc).__name__)
        return saved

    def upsert_sync_items(self, scope_key: str, items: List[SyncEntityEnvelope]) -> Tuple[int, int]:
        applied, cursor = self._fallback.upsert_sync_items(scope_key, items)
        db = self._get_client()
        if db is None or not items:
            return applied, cursor
        col = self._sync_items_col(db, scope_key)
        fs_applied = 0
        for item in items:
            doc_id = _safe_doc_id(f"{item.entityType}:{item.entityId}")
            try:
                ref = col.document(doc_id)
                snap = ref.get()
                existing_ts = int((snap.to_dict() or {}).get("updatedAtMs") or 0) if getattr(snap, "exists", False) else 0
                if existing_ts > item.updatedAtMs:
                    continue
                ref.set(item.model_dump(mode="json"))
                fs_applied += 1
            except Exception as exc:
                logger.warning("Firestore upsert_sync_items error: %s", type(exc).__name__)
        try:
            self._profiles_col(db).document(_safe_doc_id(scope_key)).set({"syncCursorMs": cursor}, merge=True)
        except Exception:
            pass
        return max(applied, fs_applied), cursor

    def pull_sync_items(
        self,
        scope_key: str,
        since_ms: int = 0,
        limit: int = 400,
    ) -> Tuple[List[SyncEntityEnvelope], int, bool]:
        db = self._get_client()
        if db is None:
            return self._fallback.pull_sync_items(scope_key, since_ms=since_ms, limit=limit)
        try:
            col = self._sync_items_col(db, scope_key)
            snaps = col.where("updatedAtMs", ">", since_ms).order_by("updatedAtMs").limit(limit + 1).stream()
            items: List[SyncEntityEnvelope] = []
            for snap in snaps:
                data = snap.to_dict()
                if isinstance(data, dict):
                    items.append(SyncEntityEnvelope.model_validate(data))
            has_more = len(items) > limit
            sliced = items[:limit]
            cursor = max([since_ms, _utc_now_ms()] + [i.updatedAtMs for i in sliced])
            return sliced, cursor, has_more
        except Exception as exc:
            logger.warning("Firestore pull_sync_items fallback: %s", type(exc).__name__)
            return self._fallback.pull_sync_items(scope_key, since_ms=since_ms, limit=limit)

    def link_guest_to_account(self, guest_scope_key: str, account_scope_key: str) -> Dict[str, int]:
        stats = self._fallback.link_guest_to_account(guest_scope_key, account_scope_key)
        db = self._get_client()
        if db is None:
            return stats
        try:
            sigs = self.list_recent_signals(guest_scope_key, limit=250)
            if sigs:
                acc, _, _ = self.ingest_signals(account_scope_key, sigs)
                stats["movedSignals"] = max(stats["movedSignals"], acc)
            items, _, _ = self.pull_sync_items(guest_scope_key, since_ms=0, limit=500)
            if items:
                app_cnt, _ = self.upsert_sync_items(account_scope_key, items)
                stats["movedSyncItems"] = max(stats["movedSyncItems"], app_cnt)
        except Exception as exc:
            logger.warning("Firestore link_guest_to_account partial fallback: %s", type(exc).__name__)
        return stats

    def delete_scope_data(self, scope_key: str) -> bool:
        had_local = self._fallback.delete_scope_data(scope_key)
        db = self._get_client()
        if db is None:
            return had_local
        try:
            doc_ref = self._profiles_col(db).document(_safe_doc_id(scope_key))
            for sub in ("signals", "sync_items"):
                for snap in doc_ref.collection(sub).limit(500).stream():
                    snap.reference.delete()
            doc_ref.delete()
            return True
        except Exception as exc:
            logger.warning("Firestore delete_scope_data error: %s", type(exc).__name__)
            return had_local

    def get_operational_stats(self) -> Dict[str, Any]:
        stats = self._fallback.get_operational_stats()
        stats["storageBackend"] = "firestore" if self._get_client() is not None else "in_memory_fallback"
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
