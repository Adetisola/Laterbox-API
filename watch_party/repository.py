"""SQLite WAL repository for Laterbox Watch Party V1."""

from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
import json
import os
import re
import secrets
import sqlite3
import statistics
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import security
from storage.sqlite_firestore import SqliteFirestoreClient, get_sqlite_firestore_client
from watch_party.models import (
    MyWatchPartyHistoryResponse,
    WatchPartyHistoryItem,
    WatchPartyMyParticipant,
    WatchPartyQueueItem,
    WatchPartyParticipantPublic,
    WatchPartyReactionEvent,
    WatchPartyReactionsResponse,
    WatchPartyRoomResponse,
    WatchPartyShareMetadataResponse,
)
from watch_party.validation import (
    PASSCODE_MAX_LEN,
    WatchPartyError,
    generate_invite_token,
    hash_passcode,
    normalize_alias,
    validate_alias,
    validate_invite_token,
    validate_optional_text,
    validate_optional_url,
    validate_party_name,
    validate_passcode,
    validate_reaction_id,
    verify_passcode,
)

IMMEDIATE_LEAD_SECONDS = int(os.getenv("WATCH_PARTY_IMMEDIATE_LEAD_SECONDS", "60"))
STALE_PRESENCE_MS = int(os.getenv("WATCH_PARTY_STALE_PRESENCE_MS", "45000"))
FALLBACK_MOVIE_DURATION_MS = 180 * 60 * 1000
FALLBACK_EPISODE_DURATION_MS = 75 * 60 * 1000
MIN_CALIBRATED_DURATION_MS = 3 * 60 * 1000
MAX_DURATION_MS = 300 * 60 * 1000
RETENTION_AFTER_END_MS = 7 * 24 * 60 * 60 * 1000
MAX_SCHEDULE_AHEAD_MS = 30 * 24 * 60 * 60 * 1000
PAST_SKEW_TOLERANCE_MS = 5 * 1000
SOLE_ACTIVE_CALIBRATION_LIVE_MS = int(os.getenv("WATCH_PARTY_SOLE_CALIBRATION_LIVE_MS", "15000"))
REACTION_TTL_MS = 120_000
MAX_REACTIONS_PER_ROOM = 200
_REACTION_WINDOW_MS = 10_000
_REACTION_MAX_PER_WINDOW = 10

ALLOWED_PROVIDERS = frozenset({"moviebox", "ia", "tmdb", "tvmaze", "canonical", "fixture"})
ALLOWED_CONTENT_TYPES = frozenset({"movie", "episode"})
_SAFE_SUBJECT_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_SCRYPT_SEMAPHORE = threading.BoundedSemaphore(4)

MAX_QUEUE_SIZE = 5
_MEDIA_COLUMNS = (
    "content_type", "provider_id", "subject_id", "season_number", "episode_number",
    "content_title", "episode_title", "poster_url", "backdrop_url", "release_year",
)
_MEDIA_ID_COLUMNS = ("provider_id", "subject_id", "season_number", "episode_number")

_ROOM_COLUMNS = (
    "room_id",
    "invite_token",
    "party_name",
    "host_identity_key",
    "content_type",
    "provider_id",
    "subject_id",
    "season_number",
    "episode_number",
    "content_title",
    "episode_title",
    "poster_url",
    "backdrop_url",
    "release_year",
    "duration_ms",
    "duration_source",
    "scheduled_start_at_ms",
    "playback_started_at_ms",
    "state",
    "passcode_hash",
    "created_at_ms",
    "updated_at_ms",
    "completed_at_ms",
    "expires_at_ms",
    "start_mode",
    "queue_json",
    "queue_position",
    "queue_revision",
)
_ROOM_SELECT_SQL = f"SELECT {', '.join(_ROOM_COLUMNS)} FROM lb_watch_party_rooms"

_PARTICIPANT_COLUMNS = (
    "participant_id",
    "room_id",
    "identity_key",
    "display_alias",
    "normalized_alias",
    "is_anonymous",
    "role",
    "presence",
    "session_id",
    "joined_at_ms",
    "last_heartbeat_at_ms",
    "reported_duration_ms",
    "reported_duration_hits",
)
_PARTICIPANT_SELECT_SQL = f"SELECT {', '.join(_PARTICIPANT_COLUMNS)} FROM lb_watch_party_participants"


def _row_to_dict(columns: Tuple[str, ...], row: Tuple[Any, ...]) -> Dict[str, Any]:
    return {col: row[idx] for idx, col in enumerate(columns)}


def _build_invite_url(invite_token: str) -> str:
    return f"{security.get_public_site_url()}/party/{invite_token}"


def _compute_target_position_ms(room: Dict[str, Any], now_ms: int) -> int:
    state = room["state"]
    duration_ms = int(room["duration_ms"])
    if state == "SCHEDULED":
        return 0
    if state == "LIVE":
        started = room["playback_started_at_ms"]
        if started is None:
            started = room["scheduled_start_at_ms"]
        return min(duration_ms, max(0, int(now_ms) - int(started)))
    if state == "COMPLETED":
        return duration_ms
    return 0


class _SlidingWindowLimiter:
    """Thread-safe sliding-window rate limiter with bounded LRU key storage."""

    def __init__(self, max_events: int, window_ms: int, max_keys: int = 10_000) -> None:
        self._max_events = int(max_events)
        self._window_ms = int(window_ms)
        self._max_keys = int(max_keys)
        self._lock = threading.Lock()
        self._buckets: OrderedDict[Any, List[int]] = OrderedDict()

    def _prune_locked(self, cutoff: int) -> None:
        if len(self._buckets) < self._max_keys:
            return
        stale = [k for k, vals in self._buckets.items() if not vals or vals[-1] <= cutoff]
        for k in stale:
            self._buckets.pop(k, None)
        while len(self._buckets) >= self._max_keys:
            self._buckets.popitem(last=False)

    def check_allowed(self, key: Any, now_ms: int) -> Tuple[bool, int]:
        cutoff = now_ms - self._window_ms
        with self._lock:
            self._prune_locked(cutoff)
            entries = [ts for ts in self._buckets.get(key, ()) if ts > cutoff]
            if entries:
                self._buckets[key] = entries
                self._buckets.move_to_end(key)
            else:
                self._buckets.pop(key, None)
            if len(entries) >= self._max_events:
                retry_after_ms = max(1000, self._window_ms - (now_ms - entries[0]))
                return False, max(1, (retry_after_ms + 999) // 1000)
            return True, 0

    def record(self, key: Any, now_ms: int) -> None:
        cutoff = now_ms - self._window_ms
        with self._lock:
            self._prune_locked(cutoff)
            entries = [ts for ts in self._buckets.get(key, ()) if ts > cutoff]
            entries.append(now_ms)
            self._buckets[key] = entries
            self._buckets.move_to_end(key)

    def check_and_record(self, key: Any, now_ms: int) -> Tuple[bool, int]:
        cutoff = now_ms - self._window_ms
        with self._lock:
            self._prune_locked(cutoff)
            entries = [ts for ts in self._buckets.get(key, ()) if ts > cutoff]
            if len(entries) >= self._max_events:
                self._buckets[key] = entries
                self._buckets.move_to_end(key)
                retry_after_ms = max(1000, self._window_ms - (now_ms - entries[0]))
                return False, max(1, (retry_after_ms + 999) // 1000)
            entries.append(now_ms)
            self._buckets[key] = entries
            self._buckets.move_to_end(key)
            return True, 0

    def release_last(self, key: Any, timestamp_ms: int) -> None:
        with self._lock:
            entries = self._buckets.get(key)
            if not entries:
                return
            for idx in range(len(entries) - 1, -1, -1):
                if entries[idx] == timestamp_ms:
                    entries.pop(idx)
                    break
            if not entries:
                self._buckets.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()


_ROOM_CREATE_WINDOW_MS = 5 * 60 * 1000
_PASSCODE_FAIL_WINDOW_MS = 5 * 60 * 1000
_ROOM_CREATE_MAX = 10
_PASSCODE_FAIL_IDENTITY_MAX = 8
_PASSCODE_FAIL_IP_MAX = 16


class WatchPartyRepository:
    def __init__(
        self,
        client: Optional[SqliteFirestoreClient] = None,
        *,
        now_ms_fn: Optional[Callable[[], int]] = None,
        immediate_lead_seconds: Optional[int] = None,
        stale_presence_ms: Optional[int] = None,
    ) -> None:
        self._client_override = client
        self._now_ms_fn = now_ms_fn or (lambda: int(time.time() * 1000))
        self._immediate_lead_seconds = (
            IMMEDIATE_LEAD_SECONDS if immediate_lead_seconds is None else int(immediate_lead_seconds)
        )
        self._stale_presence_ms = STALE_PRESENCE_MS if stale_presence_ms is None else int(stale_presence_ms)
        self._create_limiter = _SlidingWindowLimiter(_ROOM_CREATE_MAX, _ROOM_CREATE_WINDOW_MS)
        self._passcode_identity_limiter = _SlidingWindowLimiter(
            _PASSCODE_FAIL_IDENTITY_MAX, _PASSCODE_FAIL_WINDOW_MS
        )
        self._passcode_ip_limiter = _SlidingWindowLimiter(_PASSCODE_FAIL_IP_MAX, _PASSCODE_FAIL_WINDOW_MS)
        self._reaction_limiter = _SlidingWindowLimiter(_REACTION_MAX_PER_WINDOW, _REACTION_WINDOW_MS)
        self._reaction_waiters_lock = threading.Lock()
        self._reaction_waiters: Dict[str, Set[Tuple[asyncio.AbstractEventLoop, asyncio.Event]]] = {}
        # In-memory bounded ring buffer of pre-serialized SSE frames per room for zero-DB fanout.
        self._reaction_ring: Dict[str, deque] = {}
        self._room_ended_state: Dict[str, str] = {}
        self._room_session_versions: Dict[Tuple[str, str], Optional[str]] = {}

    def _get_client(self) -> SqliteFirestoreClient:
        if self._client_override is not None:
            return self._client_override
        return get_sqlite_firestore_client()

    def now_ms(self) -> int:
        return int(self._now_ms_fn())

    def reset_rate_limiters(self) -> None:
        self._create_limiter.clear()
        self._passcode_identity_limiter.clear()
        self._passcode_ip_limiter.clear()
        self._reaction_limiter.clear()

    def register_reaction_waiter(
        self,
        room_id: str,
        loop: asyncio.AbstractEventLoop,
        event: asyncio.Event,
    ) -> None:
        with self._reaction_waiters_lock:
            self._reaction_waiters.setdefault(room_id, set()).add((loop, event))

    def unregister_reaction_waiter(
        self,
        room_id: str,
        loop: asyncio.AbstractEventLoop,
        event: asyncio.Event,
    ) -> None:
        with self._reaction_waiters_lock:
            waiters = self._reaction_waiters.get(room_id)
            if not waiters:
                return
            waiters.discard((loop, event))
            if not waiters:
                self._reaction_waiters.pop(room_id, None)

    def _publish_reaction_frame(
        self,
        room_id: str,
        ev_obj: WatchPartyReactionEvent,
        expires_at_ms: int,
    ) -> None:
        frame = f"id: {ev_obj.event_id}\nevent: reaction\ndata: {ev_obj.model_dump_json()}\n\n"
        with self._reaction_waiters_lock:
            ring = self._reaction_ring.get(room_id)
            if ring is None:
                if len(self._reaction_ring) >= 512:
                    evicted_room_id = next(iter(self._reaction_ring))
                    self._reaction_ring.pop(evicted_room_id, None)
                ring = deque(maxlen=MAX_REACTIONS_PER_ROOM)
                self._reaction_ring[room_id] = ring
            ring.append((ev_obj.event_id, frame, expires_at_ms))

    def _mark_room_ended(self, room_id: str, state: str) -> None:
        with self._reaction_waiters_lock:
            if len(self._room_ended_state) >= 512:
                self._room_ended_state.pop(next(iter(self._room_ended_state)), None)
            self._room_ended_state[room_id] = state

    def _sync_terminal_room_state(self, room: Dict[str, Any]) -> None:
        state = str(room.get("state") or "")
        if state in ("CANCELLED", "COMPLETED", "EXPIRED"):
            room_id = str(room["room_id"])
            with self._reaction_waiters_lock:
                already_marked = self._room_ended_state.get(room_id) == state
            if not already_marked:
                self._mark_room_ended(room_id, state)
                self._notify_reaction_waiters(room_id)

    def _invalidate_room_member_cache(self, room_id: str, identity_key: str, session_id: Optional[str]) -> None:
        with self._reaction_waiters_lock:
            if len(self._room_session_versions) >= 4096:
                self._room_session_versions.clear()
            self._room_session_versions[(room_id, identity_key)] = session_id

    def try_read_reaction_frames_fast(
        self,
        *,
        room_id: str,
        caller_identity_key: str,
        session_id: Optional[str],
        after_id: int,
    ) -> Tuple[Optional[List[Tuple[int, str]]], Optional[str]]:
        """O(1) in-memory SSE fanout reader. Returns (frames_or_None_for_db_fallback, ended_state_or_None)."""
        current_ms = self.now_ms()
        with self._reaction_waiters_lock:
            ended = self._room_ended_state.get(room_id)
            if ended is not None:
                return None, ended
            tracked_sess = self._room_session_versions.get((room_id, caller_identity_key))
            if tracked_sess == "__LEFT__":
                return None, "not_member"
            clean_sess = (session_id or "").strip()
            if tracked_sess and clean_sess and tracked_sess != clean_sess:
                return None, "session_superseded"
            ring = self._reaction_ring.get(room_id)
            if not ring:
                return None, None
            # Global event IDs can have gaps from other rooms or workers.
            # Only a contiguous sequence proves that advancing this cursor is safe.
            frames = []
            next_id = max(0, after_id) + 1
            for ev_id, frame, exp_ms in sorted(ring):
                if ev_id <= after_id:
                    continue
                if ev_id != next_id:
                    return None, None
                next_id += 1
                if exp_ms > current_ms:
                    frames.append((ev_id, frame))
            return frames, None

    def _notify_reaction_waiters(self, room_id: str) -> None:
        with self._reaction_waiters_lock:
            waiters = list(self._reaction_waiters.get(room_id, ()))
        for loop, event in waiters:
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:
                pass

    def _check_passcode_rate_limit(self, identity_key: str, client_ip: str, invite_token: str, now_ms: int) -> None:
        ok_id, retry_id = self._passcode_identity_limiter.check_allowed((identity_key, invite_token), now_ms)
        if not ok_id:
            raise WatchPartyError(
                "rate_limited",
                "Too many incorrect passcode attempts. Please wait a moment and try again.",
                429,
                headers={"Retry-After": str(retry_id)},
            )
        ok_ip, retry_ip = self._passcode_ip_limiter.check_allowed((client_ip, invite_token), now_ms)
        if not ok_ip:
            raise WatchPartyError(
                "rate_limited",
                "Too many incorrect passcode attempts from this network. Please try again later.",
                429,
                headers={"Retry-After": str(retry_ip)},
            )

    def _reserve_passcode_attempt(self, identity_key: str, client_ip: str, invite_token: str, now_ms: int) -> None:
        id_key = (identity_key, invite_token)
        ip_key = (client_ip, invite_token)
        ok_id, retry_id = self._passcode_identity_limiter.check_and_record(id_key, now_ms)
        if not ok_id:
            raise WatchPartyError(
                "rate_limited",
                "Too many incorrect passcode attempts. Please wait a moment and try again.",
                429,
                headers={"Retry-After": str(retry_id)},
            )
        ok_ip, retry_ip = self._passcode_ip_limiter.check_and_record(ip_key, now_ms)
        if not ok_ip:
            self._passcode_identity_limiter.release_last(id_key, now_ms)
            raise WatchPartyError(
                "rate_limited",
                "Too many incorrect passcode attempts from this network. Please try again later.",
                429,
                headers={"Retry-After": str(retry_ip)},
            )

    def _release_passcode_attempt(self, identity_key: str, client_ip: str, invite_token: str, now_ms: int) -> None:
        self._passcode_identity_limiter.release_last((identity_key, invite_token), now_ms)
        self._passcode_ip_limiter.release_last((client_ip, invite_token), now_ms)

    def _verify_passcode_guarded(self, passcode: str, passcode_hash: str) -> bool:
        acquired = _SCRYPT_SEMAPHORE.acquire(timeout=0.25)
        if not acquired:
            raise WatchPartyError(
                "rate_limited",
                "Passcode verification is busy. Please try again momentarily.",
                429,
                headers={"Retry-After": "1"},
            )
        try:
            return verify_passcode(passcode, passcode_hash)
        finally:
            _SCRYPT_SEMAPHORE.release()

    def _record_passcode_failure(self, identity_key: str, client_ip: str, invite_token: str, now_ms: int) -> None:
        self._passcode_identity_limiter.record((identity_key, invite_token), now_ms)
        self._passcode_ip_limiter.record((client_ip, invite_token), now_ms)

    @staticmethod
    def _validate_queue_item(
        *,
        content_type: Optional[str] = None,
        provider_id: Optional[str] = None,
        subject_id: Optional[str] = None,
        season_number: Optional[int] = None,
        episode_number: Optional[int] = None,
        content_title: Optional[str] = None,
        episode_title: Optional[str] = None,
        poster_url: Optional[str] = None,
        backdrop_url: Optional[str] = None,
        release_year: Optional[str] = None,
        canonical_duration_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        clean_content_type = (content_type or "").strip().lower()
        if clean_content_type not in ALLOWED_CONTENT_TYPES:
            raise WatchPartyError("invalid_content", "Content type must be 'movie' or 'episode'.", 400)

        clean_provider_id = (provider_id or "").strip().lower()
        if clean_provider_id not in ALLOWED_PROVIDERS:
            raise WatchPartyError("invalid_content", "Unsupported content provider.", 400)

        clean_subject_id = (subject_id or "").strip()
        if not clean_subject_id or ".." in clean_subject_id or not _SAFE_SUBJECT_ID_RE.fullmatch(clean_subject_id):
            raise WatchPartyError("invalid_content", "Invalid content identifier.", 400)

        clean_title = validate_optional_text(content_title, max_len=200)
        if not clean_title:
            raise WatchPartyError("invalid_content", "Content title is required.", 400)

        if clean_content_type == "episode":
            if (
                season_number is None
                or episode_number is None
                or isinstance(season_number, bool)
                or isinstance(episode_number, bool)
                or int(season_number) < 1
                or int(episode_number) < 1
            ):
                raise WatchPartyError("invalid_content", "Season and episode numbers are required for episodes.", 400)
            clean_season = int(season_number)
            clean_episode = int(episode_number)
            clean_episode_title = validate_optional_text(episode_title, max_len=200)
        else:
            clean_season = None
            clean_episode = None
            clean_episode_title = None

        valid_client_duration: Optional[int] = None
        if (
            canonical_duration_ms is not None
            and not isinstance(canonical_duration_ms, bool)
            and MIN_CALIBRATED_DURATION_MS <= int(canonical_duration_ms) <= MAX_DURATION_MS
        ):
            valid_client_duration = int(canonical_duration_ms)

        return {
            "content_type": clean_content_type,
            "provider_id": clean_provider_id,
            "subject_id": clean_subject_id,
            "season_number": clean_season,
            "episode_number": clean_episode,
            "content_title": clean_title,
            "episode_title": clean_episode_title,
            "poster_url": validate_optional_url(poster_url),
            "backdrop_url": validate_optional_url(backdrop_url),
            "release_year": validate_optional_text(release_year, max_len=16),
            "client_duration_ms": valid_client_duration,
        }

    def validate_queue(
        self,
        current: Dict[str, Any],
        items: List[WatchPartyQueueItem],
        position: int = 0,
    ) -> List[Dict[str, Any]]:
        if position + len(items) >= MAX_QUEUE_SIZE:
            raise WatchPartyError("queue_limit", "A Watch Party can play up to five items.", 400)
        seen = {tuple(current[key] for key in _MEDIA_ID_COLUMNS)}
        queue = []
        for raw in items:
            item = self._validate_queue_item(**raw.model_dump())
            identity = tuple(item[key] for key in _MEDIA_ID_COLUMNS)
            if identity in seen:
                raise WatchPartyError("duplicate_queue_item", "Each movie or episode can only appear once in the queue.", 400)
            seen.add(identity)
            queue.append(item)
        return queue

    @staticmethod
    def _read_queue(room: Dict[str, Any]) -> List[Dict[str, Any]]:
        return json.loads(room.get("queue_json") or "[]")

    def _queue_duration_ms(self, queue: List[Dict[str, Any]]) -> int:
        return sum(self._resolve_initial_duration(
            content_type=item["content_type"], backend_duration_ms=None, client_duration_ms=item["client_duration_ms"],
        )[0] for item in queue)

    def validate_create_inputs(
        self,
        *,
        party_name: Optional[str] = None,
        content_type: Optional[str] = None,
        provider_id: Optional[str] = None,
        subject_id: Optional[str] = None,
        season_number: Optional[int] = None,
        episode_number: Optional[int] = None,
        content_title: Optional[str] = None,
        episode_title: Optional[str] = None,
        poster_url: Optional[str] = None,
        backdrop_url: Optional[str] = None,
        release_year: Optional[str] = None,
        canonical_duration_ms: Optional[int] = None,
        start_mode: Optional[str] = "now",
        scheduled_start_at_ms: Optional[int] = None,
        passcode: Optional[str] = None,
        host_alias: Optional[str] = None,
        now_ms: int,
    ) -> Dict[str, Any]:
        clean_party_name = validate_party_name(party_name)
        clean_alias = validate_alias(host_alias)
        clean_passcode = validate_passcode(passcode)

        media = self._validate_queue_item(
            content_type=content_type, provider_id=provider_id, subject_id=subject_id,
            season_number=season_number, episode_number=episode_number, content_title=content_title,
            episode_title=episode_title, poster_url=poster_url, backdrop_url=backdrop_url,
            release_year=release_year, canonical_duration_ms=canonical_duration_ms,
        )

        clean_start_mode = (start_mode or "now").strip().lower()
        if clean_start_mode == "now":
            resolved_start_ms = now_ms + self._immediate_lead_seconds * 1000
        elif clean_start_mode == "scheduled":
            if (
                scheduled_start_at_ms is None
                or isinstance(scheduled_start_at_ms, bool)
                or int(scheduled_start_at_ms) <= 0
            ):
                raise WatchPartyError("invalid_schedule", "A valid scheduled start time is required.", 400)
            sched_ms = int(scheduled_start_at_ms)
            if sched_ms < now_ms - PAST_SKEW_TOLERANCE_MS:
                raise WatchPartyError("invalid_schedule", "Scheduled start time cannot be in the past.", 400)
            if sched_ms > now_ms + MAX_SCHEDULE_AHEAD_MS:
                raise WatchPartyError("invalid_schedule", "Scheduled start time cannot be more than 30 days ahead.", 400)
            resolved_start_ms = max(now_ms, sched_ms)
        else:
            raise WatchPartyError("invalid_schedule", "Start mode must be 'now' or 'scheduled'.", 400)

        return {
            "party_name": clean_party_name,
            "host_alias": clean_alias,
            "passcode": clean_passcode,
            **media,
            "start_mode": clean_start_mode,
            "scheduled_start_at_ms": resolved_start_ms,
        }

    def _infer_start_mode(self, room: Dict[str, Any]) -> str:
        raw_mode = str(room.get("start_mode") or "").strip().lower()
        if raw_mode in ("now", "scheduled"):
            return raw_mode
        delta_ms = int(room["scheduled_start_at_ms"]) - int(room["created_at_ms"])
        if delta_ms > (self._immediate_lead_seconds + 60) * 1000:
            return "scheduled"
        return "now"

    def _resolve_initial_duration(
        self,
        *,
        content_type: str,
        backend_duration_ms: Optional[int],
        client_duration_ms: Optional[int],
    ) -> Tuple[int, str]:
        if (
            backend_duration_ms is not None
            and not isinstance(backend_duration_ms, bool)
            and MIN_CALIBRATED_DURATION_MS <= int(backend_duration_ms) <= MAX_DURATION_MS
        ):
            return int(backend_duration_ms), "canonical"
        if (
            client_duration_ms is not None
            and not isinstance(client_duration_ms, bool)
            and MIN_CALIBRATED_DURATION_MS <= int(client_duration_ms) <= MAX_DURATION_MS
        ):
            return int(client_duration_ms), "client_canonical"
        fallback = FALLBACK_MOVIE_DURATION_MS if content_type == "movie" else FALLBACK_EPISODE_DURATION_MS
        return fallback, "fallback_default"

    def _fetch_room_by_token_locked(self, conn: sqlite3.Connection, invite_token: str) -> Optional[Dict[str, Any]]:
        row = conn.execute(f"{_ROOM_SELECT_SQL} WHERE invite_token = ?", (invite_token,)).fetchone()
        if row is None:
            return None
        return _row_to_dict(_ROOM_COLUMNS, row)

    def _fetch_participants_locked(self, conn: sqlite3.Connection, room_id: str) -> List[Dict[str, Any]]:
        rows = conn.execute(
            f"{_PARTICIPANT_SELECT_SQL} WHERE room_id = ? ORDER BY joined_at_ms ASC, participant_id ASC",
            (room_id,),
        ).fetchall()
        return [_row_to_dict(_PARTICIPANT_COLUMNS, row) for row in rows]

    def _advance_queue_locked(
        self, conn: sqlite3.Connection, room: Dict[str, Any], starts_at_ms: int, now_ms: int,
    ) -> Dict[str, Any]:
        item, *remaining = self._read_queue(room)
        duration, duration_source = self._resolve_initial_duration(
            content_type=item["content_type"], backend_duration_ms=None, client_duration_ms=item["client_duration_ms"],
        )
        updated = {
            **room,
            **{key: item[key] for key in _MEDIA_COLUMNS},
            "duration_ms": duration,
            "duration_source": duration_source,
            "playback_started_at_ms": starts_at_ms,
            "queue_json": json.dumps(remaining),
            "queue_position": int(room["queue_position"]) + 1,
            "queue_revision": int(room["queue_revision"]) + 1,
            "updated_at_ms": now_ms,
            "state": "LIVE",
        }
        changed_columns = (*_MEDIA_COLUMNS, "duration_ms", "duration_source", "playback_started_at_ms",
                           "queue_json", "queue_position", "queue_revision", "updated_at_ms", "state")
        assignments = ", ".join(f"{key} = ?" for key in changed_columns)
        conn.execute(
            f"UPDATE lb_watch_party_rooms SET {assignments} WHERE room_id = ?",
            (*[updated[key] for key in changed_columns], room["room_id"]),
        )
        conn.execute(
            "UPDATE lb_watch_party_participants SET reported_duration_ms = NULL, reported_duration_hits = 0 WHERE room_id = ?",
            (room["room_id"],),
        )
        return updated

    def change_queue(
        self, *, invite_token: str, host_identity: str, expected_revision: int,
        items: Optional[List[WatchPartyQueueItem]], session_id: Optional[str],
    ) -> WatchPartyRoomResponse:
        if not validate_invite_token(invite_token):
            raise WatchPartyError("room_not_found", "Watch party not found.", 404)
        now_ms = self.now_ms()
        pending_err: Optional[WatchPartyError] = None
        room: Optional[Dict[str, Any]] = None
        participants: List[Dict[str, Any]] = []
        with self._get_client().sql_transaction() as conn:
            room = self._fetch_room_by_token_locked(conn, invite_token.strip())
            if room is None:
                raise WatchPartyError("room_not_found", "Watch party not found.", 404)
            if room["host_identity_key"] != host_identity:
                raise WatchPartyError("not_host", "Only the host can edit the queue.", 403)
            participants = self._fetch_participants_locked(conn, room["room_id"])
            self._validate_member_session(participants, host_identity, session_id, require_session=True)
            room, participants = self._evaluate_room_state_locked(conn, room, participants, now_ms)
            if room["state"] == "EXPIRED":
                pending_err = WatchPartyError("room_expired", "This Watch Party has expired.", 410)
            elif room["state"] not in ("SCHEDULED", "LIVE"):
                pending_err = WatchPartyError("room_ended", "This Watch Party has ended.", 409)
            elif room["queue_revision"] != expected_revision:
                pending_err = WatchPartyError(
                    "queue_changed",
                    "The queue changed. Check the latest queue and try again.",
                    409,
                )
            elif items is None:
                if room["state"] != "LIVE" or not self._read_queue(room):
                    pending_err = WatchPartyError("no_next_item", "There's no upcoming item to start.", 409)
                else:
                    room = self._advance_queue_locked(conn, room, now_ms, now_ms)
            else:
                queue = self.validate_queue(room, items, position=room["queue_position"])
                start_ms = room["playback_started_at_ms"] or room["scheduled_start_at_ms"]
                expires = start_ms + room["duration_ms"] + self._queue_duration_ms(queue) + RETENTION_AFTER_END_MS
                room = {**room, "queue_json": json.dumps(queue), "queue_revision": expected_revision + 1,
                        "expires_at_ms": expires, "updated_at_ms": now_ms}
                conn.execute(
                    "UPDATE lb_watch_party_rooms SET queue_json = ?, queue_revision = ?, expires_at_ms = ?, updated_at_ms = ? WHERE room_id = ?",
                    (room["queue_json"], room["queue_revision"], expires, now_ms, room["room_id"]),
                )
        if room is not None:
            self._sync_terminal_room_state(room)
        if pending_err is not None:
            raise pending_err
        assert room is not None
        return self._build_room_response(room, participants, caller_identity_key=host_identity, now_ms=now_ms)

    def _evaluate_room_state_locked(
        self,
        conn: sqlite3.Connection,
        room: Dict[str, Any],
        participants: List[Dict[str, Any]],
        now_ms: int,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        room_id = room["room_id"]
        old_state = room["state"]
        state = old_state
        playback_started_at_ms = room["playback_started_at_ms"]
        completed_at_ms = room["completed_at_ms"]
        expires_at_ms = int(room["expires_at_ms"])
        duration_ms = int(room["duration_ms"])
        scheduled_start_at_ms = int(room["scheduled_start_at_ms"])
        changed = False

        if now_ms >= expires_at_ms and state != "EXPIRED":
            state = "EXPIRED"
            changed = True
        else:
            if state == "SCHEDULED" and now_ms >= scheduled_start_at_ms:
                state = "LIVE"
                playback_started_at_ms = scheduled_start_at_ms
                changed = True
            if state == "LIVE":
                if playback_started_at_ms is None:
                    playback_started_at_ms = scheduled_start_at_ms
                    changed = True
                while now_ms >= int(playback_started_at_ms) + duration_ms and self._read_queue(room):
                    room = self._advance_queue_locked(
                        conn, room, int(playback_started_at_ms) + duration_ms, now_ms,
                    )
                    playback_started_at_ms = room["playback_started_at_ms"]
                    duration_ms = room["duration_ms"]
                    participants = self._fetch_participants_locked(conn, room_id)
                if now_ms >= int(playback_started_at_ms) + duration_ms:
                    state = "COMPLETED"
                    completed_at_ms = int(playback_started_at_ms) + duration_ms
                    expires_at_ms = completed_at_ms + RETENTION_AFTER_END_MS
                    changed = True

        if changed:
            conn.execute(
                """
                UPDATE lb_watch_party_rooms
                SET state = ?, playback_started_at_ms = ?, completed_at_ms = ?, expires_at_ms = ?, updated_at_ms = ?
                WHERE room_id = ?
                """,
                (state, playback_started_at_ms, completed_at_ms, expires_at_ms, now_ms, room_id),
            )
            room = {
                **room,
                "state": state,
                "playback_started_at_ms": playback_started_at_ms,
                "completed_at_ms": completed_at_ms,
                "expires_at_ms": expires_at_ms,
                "updated_at_ms": now_ms,
            }

        stale_ids: List[str] = []
        updated_participants: List[Dict[str, Any]] = []
        for p in participants:
            if p["presence"] == "active" and (now_ms - int(p["last_heartbeat_at_ms"])) > self._stale_presence_ms:
                stale_ids.append(p["participant_id"])
                updated_participants.append({**p, "presence": "inactive"})
            else:
                updated_participants.append(p)

        if stale_ids:
            conn.executemany(
                "UPDATE lb_watch_party_participants SET presence = 'inactive' WHERE participant_id = ?",
                [(pid,) for pid in stale_ids],
            )

        return room, updated_participants

    def _active_count(self, participants: List[Dict[str, Any]], now_ms: int) -> int:
        return sum(
            1
            for p in participants
            if p["presence"] == "active" and (now_ms - int(p["last_heartbeat_at_ms"])) <= self._stale_presence_ms
        )

    def _build_room_response(
        self,
        room: Dict[str, Any],
        participants: List[Dict[str, Any]],
        *,
        caller_identity_key: Optional[str],
        now_ms: int,
        hide_participants_if_locked: bool = False,
    ) -> WatchPartyRoomResponse:
        requires_passcode = bool(room["passcode_hash"])
        caller_row = None
        if caller_identity_key is not None:
            for p in participants:
                if p["identity_key"] == caller_identity_key:
                    caller_row = p
                    break

        is_member = caller_row is not None and caller_row["presence"] in ("active", "inactive")
        can_rejoin = (
            caller_row is not None
            and caller_row["presence"] == "left"
            and room["state"] in ("SCHEDULED", "LIVE")
        )
        host_alias = ""
        for p in participants:
            if p["role"] == "host":
                host_alias = p["display_alias"]
                break

        my_participant: Optional[WatchPartyMyParticipant] = None
        if caller_row is not None:
            my_participant = WatchPartyMyParticipant(
                participant_id=caller_row["participant_id"],
                display_alias=caller_row["display_alias"],
                is_anonymous=bool(caller_row["is_anonymous"]),
                role=caller_row["role"],
                presence=caller_row["presence"],
                joined_at_ms=int(caller_row["joined_at_ms"]),
                last_heartbeat_at_ms=int(caller_row["last_heartbeat_at_ms"]),
                session_id=caller_row["session_id"],
            )

        if hide_participants_if_locked and requires_passcode and not (is_member or can_rejoin):
            public_participants: List[WatchPartyParticipantPublic] = []
        else:
            public_participants = [
                WatchPartyParticipantPublic(
                    participant_id=p["participant_id"],
                    display_alias=p["display_alias"],
                    is_anonymous=bool(p["is_anonymous"]),
                    role=p["role"],
                    presence=p["presence"],
                    is_me=(caller_identity_key is not None and p["identity_key"] == caller_identity_key),
                )
                for p in participants
            ]

        return WatchPartyRoomResponse(
            invite_token=room["invite_token"],
            invite_url=_build_invite_url(room["invite_token"]),
            party_name=room["party_name"],
            state=room["state"],
            content_type=room["content_type"],
            provider_id=room["provider_id"],
            subject_id=room["subject_id"],
            season_number=room["season_number"],
            episode_number=room["episode_number"],
            content_title=room["content_title"],
            episode_title=room["episode_title"],
            poster_url=room["poster_url"],
            backdrop_url=room["backdrop_url"],
            release_year=room["release_year"],
            duration_ms=int(room["duration_ms"]),
            duration_source=room["duration_source"],
            scheduled_start_at_ms=int(room["scheduled_start_at_ms"]),
            playback_started_at_ms=(
                int(room["playback_started_at_ms"]) if room["playback_started_at_ms"] is not None else None
            ),
            target_position_ms=_compute_target_position_ms(room, now_ms),
            server_time_ms=now_ms,
            completed_at_ms=int(room["completed_at_ms"]) if room["completed_at_ms"] is not None else None,
            requires_passcode=requires_passcode,
            host_alias=host_alias,
            active_participant_count=self._active_count(participants, now_ms),
            is_member=is_member,
            can_rejoin=can_rejoin,
            start_mode=self._infer_start_mode(room),
            my_participant=my_participant,
            participants=public_participants,
            queue=[
                WatchPartyQueueItem(**item, canonical_duration_ms=item["client_duration_ms"])
                for item in self._read_queue(room)
            ] if is_member or can_rejoin else [],
            queue_position=room["queue_position"],
            queue_revision=room["queue_revision"],
        )

    def _allocate_anonymous_alias_locked(self, conn: sqlite3.Connection, room_id: str) -> str:
        rows = conn.execute(
            "SELECT normalized_alias FROM lb_watch_party_participants WHERE room_id = ?",
            (room_id,),
        ).fetchall()
        taken = {str(r[0]) for r in rows}
        n = 1
        while True:
            candidate = "Anonymous" if n == 1 else f"Anonymous {n}"
            if normalize_alias(candidate) not in taken:
                return candidate
            n += 1

    def _insert_participant_atomic_locked(
        self,
        conn: sqlite3.Connection,
        *,
        room_id: str,
        identity_key: str,
        requested_alias: Optional[str],
        role: str,
        now_ms: int,
    ) -> Dict[str, Any]:
        participant_id = f"wp_p_{uuid.uuid4().hex}"
        session_id = secrets.token_urlsafe(16)

        if requested_alias is not None:
            norm = normalize_alias(requested_alias)
            existing_alias = conn.execute(
                "SELECT 1 FROM lb_watch_party_participants WHERE room_id = ? AND normalized_alias = ?",
                (room_id, norm),
            ).fetchone()
            if existing_alias is not None:
                raise WatchPartyError(
                    "alias_taken",
                    "That display name is already taken in this party. Please choose another.",
                    409,
                )
            display_alias = requested_alias
            is_anonymous = 0
            try:
                conn.execute(
                    """
                    INSERT INTO lb_watch_party_participants (
                        participant_id, room_id, identity_key, display_alias, normalized_alias,
                        is_anonymous, role, presence, session_id, joined_at_ms, last_heartbeat_at_ms,
                        reported_duration_ms, reported_duration_hits
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, NULL, 0)
                    """,
                    (participant_id, room_id, identity_key, display_alias, norm, is_anonymous, role, session_id, now_ms, now_ms),
                )
            except sqlite3.IntegrityError as exc:
                raise WatchPartyError(
                    "alias_taken",
                    "That display name is already taken in this party. Please choose another.",
                    409,
                ) from exc
        else:
            display_alias = self._allocate_anonymous_alias_locked(conn, room_id)
            norm = normalize_alias(display_alias)
            is_anonymous = 1
            conn.execute(
                """
                INSERT INTO lb_watch_party_participants (
                    participant_id, room_id, identity_key, display_alias, normalized_alias,
                    is_anonymous, role, presence, session_id, joined_at_ms, last_heartbeat_at_ms,
                    reported_duration_ms, reported_duration_hits
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, NULL, 0)
                """,
                (participant_id, room_id, identity_key, display_alias, norm, is_anonymous, role, session_id, now_ms, now_ms),
            )

        return {
            "participant_id": participant_id,
            "room_id": room_id,
            "identity_key": identity_key,
            "display_alias": display_alias,
            "normalized_alias": norm,
            "is_anonymous": is_anonymous,
            "role": role,
            "presence": "active",
            "session_id": session_id,
            "joined_at_ms": now_ms,
            "last_heartbeat_at_ms": now_ms,
            "reported_duration_ms": None,
            "reported_duration_hits": 0,
        }

    def create_room(
        self,
        *,
        host_identity_key: str,
        validated: Dict[str, Any],
        backend_duration_ms: Optional[int] = None,
        now_ms: Optional[int] = None,
    ) -> WatchPartyRoomResponse:
        current_ms = self.now_ms() if now_ms is None else int(now_ms)
        allowed, retry_after = self._create_limiter.check_and_record(host_identity_key, current_ms)
        if not allowed:
            raise WatchPartyError(
                "rate_limited",
                "Too many watch parties created recently. Please wait a few minutes and try again.",
                429,
                headers={"Retry-After": str(retry_after)},
            )

        duration_ms, duration_source = self._resolve_initial_duration(
            content_type=validated["content_type"],
            backend_duration_ms=backend_duration_ms,
            client_duration_ms=validated["client_duration_ms"],
        )
        client = self._get_client()

        # Pre-check active hosted party BEFORE running expensive scrypt hashing so callers
        # who already host a room cannot bypass rate limits to burn CPU on scrypt.
        with client.sql_transaction() as conn:
            existing_rows = conn.execute(
                f"""
                {_ROOM_SELECT_SQL}
                WHERE host_identity_key = ?
                AND state IN ('SCHEDULED', 'LIVE')
                ORDER BY created_at_ms DESC
                """,
                (host_identity_key,),
            ).fetchall()
            for existing_row in existing_rows:
                existing_room = _row_to_dict(_ROOM_COLUMNS, existing_row)
                existing_participants = self._fetch_participants_locked(conn, existing_room["room_id"])
                existing_room, _ = self._evaluate_room_state_locked(
                    conn, existing_room, existing_participants, current_ms
                )
                if existing_room["state"] in ("SCHEDULED", "LIVE"):
                    self._create_limiter.release_last(host_identity_key, current_ms)
                    raise WatchPartyError(
                        "active_hosted_party_exists",
                        "You already have an active Watch Party. Finish or cancel it before creating another.",
                        409,
                        extra={
                            "active_room": {
                                "invite_token": existing_room["invite_token"],
                                "party_name": existing_room["party_name"],
                                "state": existing_room["state"],
                            }
                        },
                    )

        if validated["passcode"] is not None:
            acquired = _SCRYPT_SEMAPHORE.acquire(timeout=0.25)
            if not acquired:
                self._create_limiter.release_last(host_identity_key, current_ms)
                raise WatchPartyError(
                    "rate_limited",
                    "Passcode processing is busy. Please try again momentarily.",
                    429,
                    headers={"Retry-After": "1"},
                )
            try:
                passcode_hash = hash_passcode(validated["passcode"])
            finally:
                _SCRYPT_SEMAPHORE.release()
        else:
            passcode_hash = None
        room_id = f"wp_r_{uuid.uuid4().hex}"
        start_mode = str(validated.get("start_mode") or "now")
        if start_mode == "now":
            scheduled_start_at_ms = current_ms + self._immediate_lead_seconds * 1000
        else:
            scheduled_start_at_ms = max(current_ms, int(validated["scheduled_start_at_ms"]))
        queue = validated.get("queue", [])
        expires_at_ms = scheduled_start_at_ms + duration_ms + self._queue_duration_ms(queue) + RETENTION_AFTER_END_MS
        state = "SCHEDULED"

        try:
            with client.sql_transaction() as conn:
                existing_rows = conn.execute(
                    f"""
                    {_ROOM_SELECT_SQL}
                    WHERE host_identity_key = ?
                    AND state IN ('SCHEDULED', 'LIVE')
                    ORDER BY created_at_ms DESC
                    """,
                    (host_identity_key,),
                ).fetchall()
                for existing_row in existing_rows:
                    existing_room = _row_to_dict(_ROOM_COLUMNS, existing_row)
                    existing_participants = self._fetch_participants_locked(conn, existing_room["room_id"])
                    existing_room, _ = self._evaluate_room_state_locked(
                        conn, existing_room, existing_participants, current_ms
                    )
                    if existing_room["state"] in ("SCHEDULED", "LIVE"):
                        raise WatchPartyError(
                            "active_hosted_party_exists",
                            "You already have an active Watch Party. Finish or cancel it before creating another.",
                            409,
                            extra={
                                "active_room": {
                                    "invite_token": existing_room["invite_token"],
                                    "party_name": existing_room["party_name"],
                                    "state": existing_room["state"],
                                }
                            },
                        )

                invite_token = generate_invite_token()
                for _ in range(5):
                    try:
                        conn.execute(
                            """
                            INSERT INTO lb_watch_party_rooms (
                                room_id, invite_token, party_name, host_identity_key,
                                content_type, provider_id, subject_id, season_number, episode_number,
                                content_title, episode_title, poster_url, backdrop_url, release_year,
                                duration_ms, duration_source, scheduled_start_at_ms, playback_started_at_ms,
                                state, passcode_hash, created_at_ms, updated_at_ms, completed_at_ms, expires_at_ms,
                                start_mode, queue_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, NULL, ?, ?, ?)
                            """,
                            (
                                room_id,
                                invite_token,
                                validated["party_name"],
                                host_identity_key,
                                validated["content_type"],
                                validated["provider_id"],
                                validated["subject_id"],
                                validated["season_number"],
                                validated["episode_number"],
                                validated["content_title"],
                                validated["episode_title"],
                                validated["poster_url"],
                                validated["backdrop_url"],
                                validated["release_year"],
                                duration_ms,
                                duration_source,
                                scheduled_start_at_ms,
                                state,
                                passcode_hash,
                                current_ms,
                                current_ms,
                                expires_at_ms,
                                start_mode,
                                json.dumps(queue),
                            ),
                        )
                        break
                    except sqlite3.IntegrityError:
                        invite_token = generate_invite_token()
                else:
                    raise RuntimeError("Failed to allocate unique watch party invite token")

                host_participant = self._insert_participant_atomic_locked(
                    conn,
                    room_id=room_id,
                    identity_key=host_identity_key,
                    requested_alias=validated["host_alias"],
                    role="host",
                    now_ms=current_ms,
                )
                room = self._fetch_room_by_token_locked(conn, invite_token)
                assert room is not None
                room, participants = self._evaluate_room_state_locked(conn, room, [host_participant], current_ms)
        except WatchPartyError as exc:
            if exc.code == "active_hosted_party_exists":
                self._create_limiter.release_last(host_identity_key, current_ms)
            raise

        return self._build_room_response(
            room,
            participants,
            caller_identity_key=host_identity_key,
            now_ms=current_ms,
        )

    def _needs_room_eval_write(self, room: Dict[str, Any], participants: List[Dict[str, Any]], now_ms: int) -> bool:
        state = room["state"]
        if state != "EXPIRED" and now_ms >= int(room["expires_at_ms"]):
            return True
        if state == "SCHEDULED" and now_ms >= int(room["scheduled_start_at_ms"]):
            return True
        if state == "LIVE":
            started_at = room["playback_started_at_ms"]
            if started_at is None:
                return True
            if now_ms >= int(started_at) + int(room["duration_ms"]):
                return True
        for p in participants:
            if p["presence"] == "active" and (now_ms - int(p["last_heartbeat_at_ms"])) > self._stale_presence_ms:
                return True
        return False

    def get_my_active_rooms(self, *, identity_key: str) -> List[WatchPartyRoomResponse]:
        current_ms = self.now_ms()
        client = self._get_client()
        results: List[WatchPartyRoomResponse] = []
        needs_write = False
        with client.sql_read() as conn:
            rows = conn.execute(
                f"""
                {_ROOM_SELECT_SQL}
                WHERE (
                    host_identity_key = ?
                    OR room_id IN (
                        SELECT room_id FROM lb_watch_party_participants
                        WHERE identity_key = ?
                    )
                )
                AND state IN ('SCHEDULED', 'LIVE')
                """,
                (identity_key, identity_key),
            ).fetchall()
            read_pairs: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
            for row in rows:
                room = _row_to_dict(_ROOM_COLUMNS, row)
                participants = self._fetch_participants_locked(conn, room["room_id"])
                if self._needs_room_eval_write(room, participants, current_ms):
                    needs_write = True
                    break
                read_pairs.append((room, participants))
            if not needs_write:
                for room, participants in read_pairs:
                    results.append(
                        self._build_room_response(
                            room,
                            participants,
                            caller_identity_key=identity_key,
                            now_ms=current_ms,
                        )
                    )
        if needs_write:
            results = []
            terminal_rooms: List[Dict[str, Any]] = []
            with client.sql_transaction() as conn:
                rows = conn.execute(
                    f"""
                    {_ROOM_SELECT_SQL}
                    WHERE (
                        host_identity_key = ?
                        OR room_id IN (
                            SELECT room_id FROM lb_watch_party_participants
                            WHERE identity_key = ?
                        )
                    )
                    AND state IN ('SCHEDULED', 'LIVE')
                    """,
                    (identity_key, identity_key),
                ).fetchall()
                for row in rows:
                    room = _row_to_dict(_ROOM_COLUMNS, row)
                    participants = self._fetch_participants_locked(conn, room["room_id"])
                    room, participants = self._evaluate_room_state_locked(conn, room, participants, current_ms)
                    if room["state"] in ("SCHEDULED", "LIVE"):
                        results.append(
                            self._build_room_response(
                                room,
                                participants,
                                caller_identity_key=identity_key,
                                now_ms=current_ms,
                            )
                        )
                    else:
                        terminal_rooms.append(room)
            for t_room in terminal_rooms:
                self._sync_terminal_room_state(t_room)

        results.sort(
            key=lambda r: (
                0 if r.state == "LIVE" else 1,
                r.scheduled_start_at_ms,
                r.invite_token,
            )
        )
        return results

    def _parse_history_cursor(self, cursor: Optional[str]) -> Optional[Tuple[int, str]]:
        if cursor is None:
            return None
        clean = cursor.strip()
        if not clean:
            return None
        parts = clean.split(":", 1)
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1]:
            raise WatchPartyError("invalid_cursor", "Invalid history pagination cursor.", 400)
        return int(parts[0]), parts[1]

    def get_my_history_rooms(
        self,
        *,
        identity_key: str,
        limit: int = 15,
        cursor: Optional[str] = None,
    ) -> MyWatchPartyHistoryResponse:
        bounded_limit = max(1, min(50, int(limit)))
        parsed_cursor = self._parse_history_cursor(cursor)
        current_ms = self.now_ms()
        client = self._get_client()

        # First check whether any still-active rooms for this identity need time-based transition.
        needs_eval_write = False
        with client.sql_read() as conn:
            active_rows = conn.execute(
                f"""
                {_ROOM_SELECT_SQL}
                WHERE (
                    host_identity_key = ?
                    OR room_id IN (
                        SELECT room_id FROM lb_watch_party_participants
                        WHERE identity_key = ?
                    )
                )
                AND state IN ('SCHEDULED', 'LIVE')
                """,
                (identity_key, identity_key),
            ).fetchall()
            for row in active_rows:
                room = _row_to_dict(_ROOM_COLUMNS, row)
                participants = self._fetch_participants_locked(conn, room["room_id"])
                if self._needs_room_eval_write(room, participants, current_ms):
                    needs_eval_write = True
                    break

        if needs_eval_write:
            terminal_history_rooms: List[Dict[str, Any]] = []
            with client.sql_transaction() as conn:
                active_rows = conn.execute(
                    f"""
                    {_ROOM_SELECT_SQL}
                    WHERE (
                        host_identity_key = ?
                        OR room_id IN (
                            SELECT room_id FROM lb_watch_party_participants
                            WHERE identity_key = ?
                        )
                    )
                    AND state IN ('SCHEDULED', 'LIVE')
                    """,
                    (identity_key, identity_key),
                ).fetchall()
                for row in active_rows:
                    room = _row_to_dict(_ROOM_COLUMNS, row)
                    participants = self._fetch_participants_locked(conn, room["room_id"])
                    room, _ = self._evaluate_room_state_locked(conn, room, participants, current_ms)
                    if room["state"] not in ("SCHEDULED", "LIVE"):
                        terminal_history_rooms.append(room)
            for t_room in terminal_history_rooms:
                self._sync_terminal_room_state(t_room)

        sort_expr = "COALESCE(completed_at_ms, updated_at_ms, scheduled_start_at_ms, created_at_ms)"
        params: List[Any] = [identity_key, identity_key]
        cursor_clause = ""
        if parsed_cursor is not None:
            cursor_ts, cursor_room_id = parsed_cursor
            cursor_clause = f"AND ({sort_expr} < ? OR ({sort_expr} = ? AND room_id < ?))"
            params.extend([cursor_ts, cursor_ts, cursor_room_id])
        params.append(bounded_limit + 1)

        items: List[WatchPartyHistoryItem] = []
        last_sort_ts: Optional[int] = None
        last_room_id: Optional[str] = None
        has_more = False

        with client.sql_read() as conn:
            rows = conn.execute(
                f"""
                SELECT {', '.join(_ROOM_COLUMNS)}, {sort_expr} AS sort_ts
                FROM lb_watch_party_rooms
                WHERE (
                    host_identity_key = ?
                    OR room_id IN (
                        SELECT room_id FROM lb_watch_party_participants
                        WHERE identity_key = ?
                    )
                )
                AND state IN ('COMPLETED', 'CANCELLED', 'EXPIRED')
                {cursor_clause}
                ORDER BY sort_ts DESC, room_id DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()

            if len(rows) > bounded_limit:
                has_more = True
                rows = rows[:bounded_limit]

            for row in rows:
                room = _row_to_dict(_ROOM_COLUMNS, row)
                sort_ts = int(row[len(_ROOM_COLUMNS)])
                participants = self._fetch_participants_locked(conn, room["room_id"])
                caller_row = next((p for p in participants if p["identity_key"] == identity_key), None)
                host_row = next((p for p in participants if p["role"] == "host"), None)
                is_host = (
                    room["host_identity_key"] == identity_key
                    or (caller_row is not None and caller_row["role"] == "host")
                )
                my_is_anon = bool(caller_row["is_anonymous"]) if caller_row is not None else False
                my_alias = (
                    None
                    if (caller_row is None or my_is_anon)
                    else str(caller_row["display_alias"])
                )
                items.append(
                    WatchPartyHistoryItem(
                        invite_token=room["invite_token"],
                        party_name=room["party_name"],
                        state=room["state"],
                        content_type=room["content_type"],
                        provider_id=room["provider_id"],
                        subject_id=room["subject_id"],
                        season_number=room["season_number"],
                        episode_number=room["episode_number"],
                        content_title=room["content_title"],
                        episode_title=room["episode_title"],
                        poster_url=room["poster_url"],
                        backdrop_url=room["backdrop_url"],
                        release_year=room["release_year"],
                        duration_ms=int(room["duration_ms"]),
                        duration_source=str(room.get("duration_source") or "fallback_default"),
                        start_mode=self._infer_start_mode(room),
                        requires_passcode=bool(room["passcode_hash"]),
                        my_role="host" if is_host else "guest",
                        my_alias=my_alias,
                        my_is_anonymous=my_is_anon,
                        host_alias=str(host_row["display_alias"]) if host_row is not None else "",
                        created_at_ms=int(room["created_at_ms"]),
                        scheduled_start_at_ms=int(room["scheduled_start_at_ms"]),
                        completed_at_ms=(
                            int(room["completed_at_ms"]) if room["completed_at_ms"] is not None else None
                        ),
                    )
                )
                last_sort_ts = sort_ts
                last_room_id = str(room["room_id"])

        next_cursor = f"{last_sort_ts}:{last_room_id}" if has_more and last_sort_ts is not None and last_room_id else None
        return MyWatchPartyHistoryResponse(
            rooms=items,
            next_cursor=next_cursor,
            has_more=has_more,
            server_time_ms=current_ms,
        )

    def _read_room_or_escalate(
        self,
        token: str,
        current_ms: int,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        client = self._get_client()
        needs_write = False
        with client.sql_read() as conn:
            room = self._fetch_room_by_token_locked(conn, token)
            if room is None:
                raise WatchPartyError("room_not_found", "Watch party not found.", 404)
            participants = self._fetch_participants_locked(conn, room["room_id"])
            if not self._needs_room_eval_write(room, participants, current_ms):
                return room, participants
            needs_write = True
        if needs_write:
            with client.sql_transaction() as conn:
                room = self._fetch_room_by_token_locked(conn, token)
                if room is None:
                    raise WatchPartyError("room_not_found", "Watch party not found.", 404)
                participants = self._fetch_participants_locked(conn, room["room_id"])
                room, participants = self._evaluate_room_state_locked(conn, room, participants, current_ms)
            self._sync_terminal_room_state(room)
            return room, participants
        raise WatchPartyError("room_not_found", "Watch party not found.", 404)

    def get_room_preview(
        self,
        *,
        invite_token: str,
        caller_identity_key: str,
    ) -> WatchPartyRoomResponse:
        if not validate_invite_token(invite_token):
            raise WatchPartyError("room_not_found", "Watch party not found.", 404)
        token = invite_token.strip()
        current_ms = self.now_ms()
        room, participants = self._read_room_or_escalate(token, current_ms)
        if room["state"] == "EXPIRED":
            raise WatchPartyError("room_expired", "This watch party has expired.", 410)

        return self._build_room_response(
            room,
            participants,
            caller_identity_key=caller_identity_key,
            now_ms=current_ms,
            hide_participants_if_locked=True,
        )

    def get_share_metadata(self, *, invite_token: str) -> WatchPartyShareMetadataResponse:
        if not validate_invite_token(invite_token):
            raise WatchPartyError("room_not_found", "Watch party not found.", 404)
        token = invite_token.strip()
        current_ms = self.now_ms()
        room, participants = self._read_room_or_escalate(token, current_ms)
        if room["state"] == "EXPIRED":
            raise WatchPartyError("room_expired", "This watch party has expired.", 410)

        return WatchPartyShareMetadataResponse(
            invite_token=room["invite_token"],
            party_name=room["party_name"],
            state=room["state"],
            content_type=room["content_type"],
            content_title=room["content_title"],
            episode_title=room["episode_title"],
            season_number=room["season_number"],
            episode_number=room["episode_number"],
            poster_url=room["poster_url"],
            scheduled_start_at_ms=int(room["scheduled_start_at_ms"]),
            requires_passcode=bool(room["passcode_hash"]),
            active_participant_count=self._active_count(participants, current_ms),
            server_time_ms=current_ms,
        )

    def verify_room_passcode(
        self,
        *,
        invite_token: str,
        passcode: Optional[str],
        caller_identity_key: str,
        client_ip: str,
    ) -> bool:
        if not validate_invite_token(invite_token):
            raise WatchPartyError("room_not_found", "Watch party not found.", 404)
        token = invite_token.strip()
        current_ms = self.now_ms()
        self._check_passcode_rate_limit(caller_identity_key, client_ip, token, current_ms)

        client = self._get_client()
        with client.sql_transaction() as conn:
            room = self._fetch_room_by_token_locked(conn, token)
            if room is None:
                raise WatchPartyError("room_not_found", "Watch party not found.", 404)
            participants = self._fetch_participants_locked(conn, room["room_id"])
            room, participants = self._evaluate_room_state_locked(conn, room, participants, current_ms)
            state = room["state"]
            passcode_hash = room["passcode_hash"]

        self._sync_terminal_room_state(room)
        if state == "EXPIRED":
            raise WatchPartyError("room_expired", "This watch party has expired.", 410)
        if state == "CANCELLED":
            raise WatchPartyError("room_cancelled", "This watch party was cancelled.", 409)
        if state == "COMPLETED":
            raise WatchPartyError("room_completed", "This watch party has already ended.", 409)
        if not passcode_hash:
            return True
        if not passcode or not str(passcode).strip():
            raise WatchPartyError("passcode_required", "A passcode is required to join this watch party.", 401)
        clean_passcode = str(passcode).strip()
        if len(clean_passcode) > PASSCODE_MAX_LEN:
            raise WatchPartyError("invalid_passcode", "Incorrect passcode. Please try again.", 403)
        # Reserve failure slot atomically BEFORE expensive scrypt verification (prevents TOCTOU burst bypass).
        self._reserve_passcode_attempt(caller_identity_key, client_ip, token, current_ms)
        try:
            ok = self._verify_passcode_guarded(clean_passcode, passcode_hash)
        except WatchPartyError:
            self._release_passcode_attempt(caller_identity_key, client_ip, token, current_ms)
            raise
        if ok:
            self._release_passcode_attempt(caller_identity_key, client_ip, token, current_ms)
            return True
        raise WatchPartyError("invalid_passcode", "Incorrect passcode. Please try again.", 403)

    def join_room(
        self,
        *,
        invite_token: str,
        caller_identity_key: str,
        client_ip: str,
        alias: Optional[str] = None,
        passcode: Optional[str] = None,
    ) -> WatchPartyRoomResponse:
        if not validate_invite_token(invite_token):
            raise WatchPartyError("room_not_found", "Watch party not found.", 404)
        token = invite_token.strip()
        requested_alias = validate_alias(alias)
        current_ms = self.now_ms()

        # Check passcode rate-limit BEFORE acquiring SQLite write lock to protect the DB from brute-force storms.
        if passcode is not None:
            self._check_passcode_rate_limit(caller_identity_key, client_ip, token, current_ms)

        client = self._get_client()
        # First check room state and whether caller already belongs to the room (no scrypt inside write lock if avoidable,
        # but check passcode safely). Wait: scrypt is local CPU only (no HTTP). Still, verify passcode before BEGIN IMMEDIATE
        # when caller is new so we don't hold SQLite write lock during scrypt (~40ms).
        with client.sql_transaction() as conn:
            room = self._fetch_room_by_token_locked(conn, token)
            if room is None:
                raise WatchPartyError("room_not_found", "Watch party not found.", 404)
            participants = self._fetch_participants_locked(conn, room["room_id"])
            room, participants = self._evaluate_room_state_locked(conn, room, participants, current_ms)
            state = room["state"]
            passcode_hash = room["passcode_hash"]
            already_has_row = any(p["identity_key"] == caller_identity_key for p in participants)

        self._sync_terminal_room_state(room)
        if state == "EXPIRED":
            raise WatchPartyError("room_expired", "This watch party has expired.", 410)
        if state == "CANCELLED":
            raise WatchPartyError("room_cancelled", "This watch party was cancelled.", 409)
        if state == "COMPLETED":
            raise WatchPartyError("room_completed", "This watch party has already ended.", 409)

        if not already_has_row and passcode_hash:
            if not passcode or not str(passcode).strip():
                raise WatchPartyError("passcode_required", "A passcode is required to join this watch party.", 401)
            clean_passcode = str(passcode).strip()
            if len(clean_passcode) > PASSCODE_MAX_LEN:
                raise WatchPartyError("invalid_passcode", "Incorrect passcode. Please try again.", 403)
            self._reserve_passcode_attempt(caller_identity_key, client_ip, token, current_ms)
            try:
                ok = self._verify_passcode_guarded(clean_passcode, passcode_hash)
            except WatchPartyError:
                self._release_passcode_attempt(caller_identity_key, client_ip, token, current_ms)
                raise
            if ok:
                self._release_passcode_attempt(caller_identity_key, client_ip, token, current_ms)
            else:
                raise WatchPartyError("invalid_passcode", "Incorrect passcode. Please try again.", 403)

        with client.sql_transaction() as conn:
            room = self._fetch_room_by_token_locked(conn, token)
            if room is None:
                raise WatchPartyError("room_not_found", "Watch party not found.", 404)
            participants = self._fetch_participants_locked(conn, room["room_id"])
            room, participants = self._evaluate_room_state_locked(conn, room, participants, current_ms)
            if room["state"] == "EXPIRED":
                raise WatchPartyError("room_expired", "This watch party has expired.", 410)
            if room["state"] == "CANCELLED":
                raise WatchPartyError("room_cancelled", "This watch party was cancelled.", 409)
            if room["state"] == "COMPLETED":
                raise WatchPartyError("room_completed", "This watch party has already ended.", 409)

            existing = next((p for p in participants if p["identity_key"] == caller_identity_key), None)
            if existing is not None:
                new_session_id = secrets.token_urlsafe(16)
                conn.execute(
                    """
                    UPDATE lb_watch_party_participants
                    SET presence = 'active', last_heartbeat_at_ms = ?, session_id = ?
                    WHERE participant_id = ?
                    """,
                    (current_ms, new_session_id, existing["participant_id"]),
                )
            else:
                inserted = self._insert_participant_atomic_locked(
                    conn,
                    room_id=room["room_id"],
                    identity_key=caller_identity_key,
                    requested_alias=requested_alias,
                    role="guest",
                    now_ms=current_ms,
                )
                new_session_id = str(inserted.get("session_id") or "").strip() or None

            participants = self._fetch_participants_locked(conn, room["room_id"])

        self._invalidate_room_member_cache(room["room_id"], caller_identity_key, new_session_id)
        if existing is not None:
            self._notify_reaction_waiters(room["room_id"])

        return self._build_room_response(
            room,
            participants,
            caller_identity_key=caller_identity_key,
            now_ms=current_ms,
        )

    def get_room_state(
        self,
        *,
        invite_token: str,
        caller_identity_key: str,
    ) -> WatchPartyRoomResponse:
        if not validate_invite_token(invite_token):
            raise WatchPartyError("room_not_found", "Watch party not found.", 404)
        token = invite_token.strip()
        current_ms = self.now_ms()
        room, participants = self._read_room_or_escalate(token, current_ms)
        if room["state"] == "EXPIRED":
            raise WatchPartyError("room_expired", "This watch party has expired.", 410)
        caller_row = next((p for p in participants if p["identity_key"] == caller_identity_key), None)
        if caller_row is None or caller_row["presence"] == "left":
            raise WatchPartyError("not_member", "You must join this watch party first.", 403)

        return self._build_room_response(
            room,
            participants,
            caller_identity_key=caller_identity_key,
            now_ms=current_ms,
        )

    def _maybe_calibrate_duration_locked(
        self,
        conn: sqlite3.Connection,
        *,
        room: Dict[str, Any],
        participants: List[Dict[str, Any]],
        caller_row: Dict[str, Any],
        reported_duration_ms: Optional[int],
        now_ms: int,
    ) -> Dict[str, Any]:
        is_fallback = room["duration_source"] == "fallback_default"
        is_legacy_episode_client_canonical = (
            room["duration_source"] == "client_canonical" and room["content_type"] == "episode"
        )
        if not (is_fallback or is_legacy_episode_client_canonical):
            return room
        if room["state"] != "LIVE":
            return room
        if reported_duration_ms is None or isinstance(reported_duration_ms, bool):
            return room
        rep_ms = int(reported_duration_ms)
        if rep_ms < MIN_CALIBRATED_DURATION_MS or rep_ms > MAX_DURATION_MS:
            return room

        prev_rep = caller_row.get("reported_duration_ms")
        prev_hits = int(caller_row.get("reported_duration_hits") or 0)
        if prev_rep is not None and prev_hits > 0:
            prev_val = int(prev_rep)
            if prev_val > 0 and abs(rep_ms - prev_val) <= prev_val * 0.02:
                new_hits = prev_hits + 1
            else:
                new_hits = 1
        else:
            new_hits = 1
        conn.execute(
            """
            UPDATE lb_watch_party_participants
            SET reported_duration_ms = ?, reported_duration_hits = ?
            WHERE participant_id = ?
            """,
            (rep_ms, new_hits, caller_row["participant_id"]),
        )
        caller_row["reported_duration_ms"] = rep_ms
        caller_row["reported_duration_hits"] = new_hits

        active_participants = [
            p
            for p in participants
            if p["presence"] == "active"
            and (now_ms - int(p["last_heartbeat_at_ms"])) <= self._stale_presence_ms
        ]
        valid_reports = [
            int(p["reported_duration_ms"])
            for p in active_participants
            if p["reported_duration_ms"] is not None
            and MIN_CALIBRATED_DURATION_MS <= int(p["reported_duration_ms"]) <= MAX_DURATION_MS
        ]
        host_active = any(p.get("role") == "host" for p in active_participants)
        host_report = next(
            (
                int(p["reported_duration_ms"])
                for p in active_participants
                if p.get("role") == "host"
                and p["reported_duration_ms"] is not None
                and MIN_CALIBRATED_DURATION_MS <= int(p["reported_duration_ms"]) <= MAX_DURATION_MS
            ),
            None,
        )

        active_count = len(active_participants)
        started_at = room["playback_started_at_ms"]
        live_elapsed = (now_ms - int(started_at)) if started_at is not None else 0

        calibrated_ms: Optional[int] = None
        calibrated_with_host = False
        if len(valid_reports) >= 2:
            med = float(statistics.median(valid_reports))
            tolerance = med * 0.05
            agreeing = [v for v in valid_reports if abs(v - med) <= tolerance]
            quorum = max(2, (active_count + 1) // 2)
            host_agrees = host_report is not None and abs(host_report - med) <= tolerance
            # When the room host is active, require host agreement so colliding guests cannot
            # override the host and shorten/terminate the room.
            if len(agreeing) >= quorum and (not host_active or host_agrees):
                calibrated_ms = int(statistics.median(agreeing))
                calibrated_with_host = host_agrees

        if calibrated_ms is None:
            if (
                active_count == 1
                and caller_row.get("role") == "host"
                and new_hits >= 2
                and live_elapsed >= SOLE_ACTIVE_CALIBRATION_LIVE_MS
            ):
                calibrated_ms = rep_ms
                calibrated_with_host = True

        # Never allow client duration calibration to retroactively complete an active room instantaneously.
        # For guest-only quorum (when host has left), also enforce a 60s safety margin above live_elapsed.
        min_safe_duration = live_elapsed if calibrated_with_host else (live_elapsed + 60_000)
        if calibrated_ms is not None and calibrated_ms <= min_safe_duration:
            calibrated_ms = None

        if calibrated_ms is not None:
            started_at = room["playback_started_at_ms"] if room["playback_started_at_ms"] is not None else room["scheduled_start_at_ms"]
            new_expires_at = int(started_at) + calibrated_ms + self._queue_duration_ms(self._read_queue(room)) + RETENTION_AFTER_END_MS
            conn.execute(
                """
                UPDATE lb_watch_party_rooms
                SET duration_ms = ?, duration_source = 'calibrated', expires_at_ms = ?, updated_at_ms = ?
                WHERE room_id = ?
                """,
                (calibrated_ms, new_expires_at, now_ms, room["room_id"]),
            )
            room = {
                **room,
                "duration_ms": calibrated_ms,
                "duration_source": "calibrated",
                "expires_at_ms": new_expires_at,
                "updated_at_ms": now_ms,
            }

        return room

    def heartbeat(
        self,
        *,
        invite_token: str,
        caller_identity_key: str,
        reported_duration_ms: Optional[int] = None,
        session_id: Optional[str] = None,
        queue_position: Optional[int] = None,
    ) -> WatchPartyRoomResponse:
        if not validate_invite_token(invite_token):
            raise WatchPartyError("room_not_found", "Watch party not found.", 404)
        token = invite_token.strip()
        current_ms = self.now_ms()
        client = self._get_client()
        pending_err: Optional[WatchPartyError] = None
        room: Optional[Dict[str, Any]] = None
        participants: List[Dict[str, Any]] = []
        with client.sql_transaction() as conn:
            room = self._fetch_room_by_token_locked(conn, token)
            if room is None:
                raise WatchPartyError("room_not_found", "Watch party not found.", 404)
            participants = self._fetch_participants_locked(conn, room["room_id"])
            room, participants = self._evaluate_room_state_locked(conn, room, participants, current_ms)
            if room["state"] == "EXPIRED":
                pending_err = WatchPartyError("room_expired", "This watch party has expired.", 410)
            else:
                caller_row = next((p for p in participants if p["identity_key"] == caller_identity_key), None)
                if caller_row is None or caller_row["presence"] == "left":
                    pending_err = WatchPartyError("not_member", "You must join this watch party first.", 403)
                else:
                    clean_session = (session_id or "").strip()
                    stored_session = str(caller_row.get("session_id") or "").strip()
                    if clean_session and stored_session and clean_session != stored_session:
                        pending_err = WatchPartyError(
                            "session_superseded",
                            "This watch party session has been superseded by a newer join.",
                            409,
                        )
                    else:
                        conn.execute(
                            """
                            UPDATE lb_watch_party_participants
                            SET presence = 'active', last_heartbeat_at_ms = ?
                            WHERE participant_id = ?
                            """,
                            (current_ms, caller_row["participant_id"]),
                        )
                        caller_row["presence"] = "active"
                        caller_row["last_heartbeat_at_ms"] = current_ms

                        prev_duration_source = room["duration_source"]
                        room = self._maybe_calibrate_duration_locked(
                            conn,
                            room=room,
                            participants=participants,
                            caller_row=caller_row,
                            reported_duration_ms=reported_duration_ms if (queue_position or 0) == room["queue_position"] else None,
                            now_ms=current_ms,
                        )
                        if prev_duration_source != "calibrated" and room["duration_source"] == "calibrated":
                            room, participants = self._evaluate_room_state_locked(conn, room, participants, current_ms)

        if room is not None:
            self._sync_terminal_room_state(room)
        if pending_err is not None:
            raise pending_err
        assert room is not None

        return self._build_room_response(
            room,
            participants,
            caller_identity_key=caller_identity_key,
            now_ms=current_ms,
        )

    def leave_room(
        self,
        *,
        invite_token: str,
        caller_identity_key: str,
        session_id: Optional[str] = None,
    ) -> WatchPartyRoomResponse:
        if not validate_invite_token(invite_token):
            raise WatchPartyError("room_not_found", "Watch party not found.", 404)
        token = invite_token.strip()
        current_ms = self.now_ms()
        client = self._get_client()
        pending_err: Optional[WatchPartyError] = None
        room: Optional[Dict[str, Any]] = None
        participants: List[Dict[str, Any]] = []
        with client.sql_transaction() as conn:
            room = self._fetch_room_by_token_locked(conn, token)
            if room is None:
                raise WatchPartyError("room_not_found", "Watch party not found.", 404)
            participants = self._fetch_participants_locked(conn, room["room_id"])
            room, participants = self._evaluate_room_state_locked(conn, room, participants, current_ms)
            if room["state"] == "EXPIRED":
                pending_err = WatchPartyError("room_expired", "This watch party has expired.", 410)
            else:
                caller_row = next((p for p in participants if p["identity_key"] == caller_identity_key), None)
                if caller_row is None:
                    pending_err = WatchPartyError("not_member", "You are not a member of this watch party.", 403)
                else:
                    clean_session = (session_id or "").strip()
                    stored_session = str(caller_row.get("session_id") or "").strip()
                    if clean_session and stored_session and clean_session != stored_session:
                        pending_err = WatchPartyError(
                            "session_superseded",
                            "This watch party session has been superseded by a newer join.",
                            409,
                        )
                    else:
                        conn.execute(
                            "UPDATE lb_watch_party_participants SET presence = 'left' WHERE participant_id = ?",
                            (caller_row["participant_id"],),
                        )
                        caller_row["presence"] = "left"

        if room is not None:
            self._sync_terminal_room_state(room)
        if pending_err is not None:
            raise pending_err
        assert room is not None
        self._invalidate_room_member_cache(room["room_id"], caller_identity_key, "__LEFT__")
        self._notify_reaction_waiters(room["room_id"])

        return self._build_room_response(
            room,
            participants,
            caller_identity_key=caller_identity_key,
            now_ms=current_ms,
        )

    def cancel_room(
        self,
        *,
        invite_token: str,
        caller_identity_key: str,
    ) -> WatchPartyRoomResponse:
        if not validate_invite_token(invite_token):
            raise WatchPartyError("room_not_found", "Watch party not found.", 404)
        token = invite_token.strip()
        current_ms = self.now_ms()
        client = self._get_client()
        pending_err: Optional[WatchPartyError] = None
        room: Optional[Dict[str, Any]] = None
        participants: List[Dict[str, Any]] = []
        with client.sql_transaction() as conn:
            room = self._fetch_room_by_token_locked(conn, token)
            if room is None:
                raise WatchPartyError("room_not_found", "Watch party not found.", 404)
            participants = self._fetch_participants_locked(conn, room["room_id"])
            room, participants = self._evaluate_room_state_locked(conn, room, participants, current_ms)

            is_host = room["host_identity_key"] == caller_identity_key or any(
                p["identity_key"] == caller_identity_key and p["role"] == "host" for p in participants
            )
            state = room["state"]
            if not is_host:
                pending_err = WatchPartyError("not_host", "Only the host can cancel this watch party.", 403)
            elif state == "EXPIRED":
                pending_err = WatchPartyError("room_expired", "This watch party has expired.", 410)
            elif state == "CANCELLED":
                pending_err = WatchPartyError("room_cancelled", "This watch party was already cancelled.", 409)
            elif state == "COMPLETED":
                pending_err = WatchPartyError("room_completed", "This watch party has already ended.", 409)
            else:
                expires_at_ms = current_ms + RETENTION_AFTER_END_MS
                conn.execute(
                    """
                    UPDATE lb_watch_party_rooms
                    SET state = 'CANCELLED', completed_at_ms = ?, expires_at_ms = ?, updated_at_ms = ?
                    WHERE room_id = ?
                    """,
                    (current_ms, expires_at_ms, current_ms, room["room_id"]),
                )
                room = {
                    **room,
                    "state": "CANCELLED",
                    "completed_at_ms": current_ms,
                    "expires_at_ms": expires_at_ms,
                    "updated_at_ms": current_ms,
                }

        if pending_err is not None:
            if room is not None:
                self._sync_terminal_room_state(room)
            raise pending_err
        assert room is not None

        self._mark_room_ended(room["room_id"], "CANCELLED")
        self._notify_reaction_waiters(room["room_id"])

        return self._build_room_response(
            room,
            participants,
            caller_identity_key=caller_identity_key,
            now_ms=current_ms,
        )

    def _validate_member_session(
        self,
        participants: List[Dict[str, Any]],
        caller_identity_key: str,
        session_id: Optional[str],
        *,
        require_session: bool = False,
    ) -> Dict[str, Any]:
        caller_row = next((p for p in participants if p["identity_key"] == caller_identity_key), None)
        if caller_row is None or caller_row["presence"] == "left":
            raise WatchPartyError("not_member", "You must join this watch party first.", 403)
        clean_session = (session_id or "").strip()
        stored_session = str(caller_row.get("session_id") or "").strip()
        if (require_session and not clean_session) or (
            clean_session != stored_session and (require_session or (clean_session and stored_session))
        ):
            raise WatchPartyError(
                "session_superseded",
                "This watch party session has been superseded by a newer join.",
                409,
            )
        return caller_row

    def send_reaction(
        self,
        *,
        invite_token: str,
        caller_identity_key: str,
        reaction_id: Optional[str],
        session_id: Optional[str] = None,
    ) -> WatchPartyReactionEvent:
        clean_reaction_id = validate_reaction_id(reaction_id)
        if not validate_invite_token(invite_token):
            raise WatchPartyError("room_not_found", "Watch party not found.", 404)
        token = invite_token.strip()
        current_ms = self.now_ms()
        client = self._get_client()
        pending_err: Optional[WatchPartyError] = None
        room: Optional[Dict[str, Any]] = None
        caller_row: Optional[Dict[str, Any]] = None
        event_id = 0
        expires_at_ms = 0
        with client.sql_transaction() as conn:
            room = self._fetch_room_by_token_locked(conn, token)
            if room is None:
                raise WatchPartyError("room_not_found", "Watch party not found.", 404)
            participants = self._fetch_participants_locked(conn, room["room_id"])
            room, participants = self._evaluate_room_state_locked(conn, room, participants, current_ms)
            if room["state"] == "EXPIRED":
                pending_err = WatchPartyError("room_expired", "This watch party has expired.", 410)
            else:
                try:
                    caller_row = self._validate_member_session(participants, caller_identity_key, session_id)
                except WatchPartyError as err:
                    pending_err = err
                if pending_err is None:
                    if room["state"] == "CANCELLED":
                        pending_err = WatchPartyError("room_cancelled", "This watch party was cancelled.", 409)
                    elif room["state"] == "COMPLETED":
                        pending_err = WatchPartyError("room_completed", "This watch party has already ended.", 409)
                    elif room["state"] != "LIVE":
                        pending_err = WatchPartyError(
                            "room_not_live", "Reactions are only available while the party is live.", 409
                        )
                if pending_err is None:
                    allowed, retry_after = self._reaction_limiter.check_and_record(
                        (caller_identity_key, room["room_id"]),
                        current_ms,
                    )
                    if not allowed:
                        pending_err = WatchPartyError(
                            "rate_limited",
                            "Too many reactions sent. Please pause briefly and try again.",
                            429,
                            headers={"Retry-After": str(retry_after)},
                        )
                if pending_err is None and caller_row is not None:
                    expires_at_ms = current_ms + REACTION_TTL_MS
                    cur = conn.execute(
                        """
                        INSERT INTO lb_watch_party_reactions (
                            room_id, participant_id, reaction_id, created_at_ms, expires_at_ms
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            room["room_id"],
                            caller_row["participant_id"],
                            clean_reaction_id,
                            current_ms,
                            expires_at_ms,
                        ),
                    )
                    event_id = int(cur.lastrowid)

                    # Bounded ephemeral retention per room via indexed OFFSET lookup (avoids O(R) NOT IN scan).
                    conn.execute(
                        "DELETE FROM lb_watch_party_reactions WHERE room_id = ? AND expires_at_ms <= ?",
                        (room["room_id"], current_ms),
                    )
                    conn.execute(
                        """
                        DELETE FROM lb_watch_party_reactions
                        WHERE room_id = ?
                          AND event_id < COALESCE(
                              (SELECT event_id FROM lb_watch_party_reactions
                               WHERE room_id = ?
                               ORDER BY event_id DESC
                               LIMIT 1 OFFSET ?),
                              0
                          )
                        """,
                        (room["room_id"], room["room_id"], MAX_REACTIONS_PER_ROOM - 1),
                    )
        if room is not None:
            self._sync_terminal_room_state(room)
        if pending_err is not None:
            raise pending_err
        assert room is not None and caller_row is not None

        ev_obj = WatchPartyReactionEvent(
            event_id=event_id,
            participant_id=caller_row["participant_id"],
            reaction_id=clean_reaction_id,
            created_at_ms=current_ms,
        )
        self._publish_reaction_frame(room["room_id"], ev_obj, expires_at_ms)
        self._notify_reaction_waiters(room["room_id"])
        return ev_obj

    def check_reaction_stream_access(
        self,
        *,
        invite_token: str,
        caller_identity_key: str,
        session_id: Optional[str] = None,
    ) -> Tuple[str, str, int, int]:
        if not validate_invite_token(invite_token):
            raise WatchPartyError("room_not_found", "Watch party not found.", 404)
        token = invite_token.strip()
        current_ms = self.now_ms()
        room, participants = self._read_room_or_escalate(token, current_ms)
        if room["state"] == "EXPIRED":
            raise WatchPartyError("room_expired", "This watch party has expired.", 410)
        self._validate_member_session(participants, caller_identity_key, session_id)
        client = self._get_client()
        with client.sql_read() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(event_id), 0) FROM lb_watch_party_reactions WHERE room_id = ? AND expires_at_ms > ?",
                (room["room_id"], current_ms),
            ).fetchone()
            latest_event_id = int(row[0] or 0) if row else 0
        return str(room["room_id"]), str(room["state"]), latest_event_id, current_ms

    def list_reactions(
        self,
        *,
        invite_token: str,
        caller_identity_key: str,
        after_id: Optional[int] = None,
        since_ms: Optional[int] = None,
        limit: int = 50,
        session_id: Optional[str] = None,
        include_from_zero: bool = False,
    ) -> WatchPartyReactionsResponse:
        if not validate_invite_token(invite_token):
            raise WatchPartyError("room_not_found", "Watch party not found.", 404)
        token = invite_token.strip()
        bounded_limit = max(1, min(100, int(limit)))
        current_ms = self.now_ms()
        room, participants = self._read_room_or_escalate(token, current_ms)
        if room["state"] == "EXPIRED":
            raise WatchPartyError("room_expired", "This watch party has expired.", 410)
        self._validate_member_session(participants, caller_identity_key, session_id)

        client = self._get_client()
        events: List[WatchPartyReactionEvent] = []
        with client.sql_read() as conn:
            latest_row = conn.execute(
                "SELECT COALESCE(MAX(event_id), 0) FROM lb_watch_party_reactions WHERE room_id = ? AND expires_at_ms > ?",
                (room["room_id"], current_ms),
            ).fetchone()
            latest_event_id = int(latest_row[0] or 0) if latest_row else 0
            if (after_id is not None and int(after_id) > 0) or (include_from_zero and after_id is not None and int(after_id) == 0):
                rows = conn.execute(
                    """
                    SELECT event_id, participant_id, reaction_id, created_at_ms
                    FROM lb_watch_party_reactions
                    WHERE room_id = ? AND event_id > ? AND expires_at_ms > ?
                    ORDER BY event_id ASC
                    LIMIT ?
                    """,
                    (room["room_id"], max(0, int(after_id)), current_ms, bounded_limit),
                ).fetchall()
                for row in rows:
                    events.append(
                        WatchPartyReactionEvent(
                            event_id=int(row[0]),
                            participant_id=str(row[1]),
                            reaction_id=str(row[2]),
                            created_at_ms=int(row[3]),
                        )
                    )
            elif since_ms is not None and int(since_ms) > 0:
                rows = conn.execute(
                    """
                    SELECT event_id, participant_id, reaction_id, created_at_ms
                    FROM lb_watch_party_reactions
                    WHERE room_id = ? AND created_at_ms >= ? AND expires_at_ms > ?
                    ORDER BY event_id ASC
                    LIMIT ?
                    """,
                    (room["room_id"], int(since_ms), current_ms, bounded_limit),
                ).fetchall()
                for row in rows:
                    events.append(
                        WatchPartyReactionEvent(
                            event_id=int(row[0]),
                            participant_id=str(row[1]),
                            reaction_id=str(row[2]),
                            created_at_ms=int(row[3]),
                        )
                    )
        max_cursor = latest_event_id
        if events:
            max_cursor = max(max_cursor, events[-1].event_id)
        return WatchPartyReactionsResponse(
            events=events,
            latest_event_id=max_cursor,
            room_state=str(room["state"]),
            server_time_ms=current_ms,
        )


_REPO_LOCK = threading.Lock()
_DEFAULT_REPO: Optional[WatchPartyRepository] = None


def get_watch_party_repository() -> WatchPartyRepository:
    global _DEFAULT_REPO
    repo = _DEFAULT_REPO
    if repo is not None:
        return repo
    with _REPO_LOCK:
        if _DEFAULT_REPO is None:
            _DEFAULT_REPO = WatchPartyRepository()
        return _DEFAULT_REPO


def set_watch_party_repository_for_testing(repo: Optional[WatchPartyRepository]) -> None:
    global _DEFAULT_REPO
    with _REPO_LOCK:
        _DEFAULT_REPO = repo
