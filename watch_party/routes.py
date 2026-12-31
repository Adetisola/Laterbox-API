"""FastAPI routes for Laterbox Watch Party V1 (mobile + website share metadata)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Callable, Dict, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

import security
from watch_party.models import (
    CreateWatchPartyRequest,
    HeartbeatRequest,
    JoinWatchPartyRequest,
    LeaveWatchPartyRequest,
    MyActiveRoomsResponse,
    MyWatchPartyHistoryResponse,
    QueueAdvanceRequest,
    QueueUpdateRequest,
    SendReactionRequest,
    VerifyPasscodeRequest,
    VerifyPasscodeResponse,
    WatchPartyReactionEvent,
    WatchPartyReactionsResponse,
    WatchPartyRoomResponse,
    WatchPartyShareMetadataResponse,
)
from watch_party.repository import get_watch_party_repository
from watch_party.validation import WatchPartyError

logger = logging.getLogger("laterbox.watch_party")

router = APIRouter(
    prefix="/watch-party/v1",
    tags=["watch-party"],
    dependencies=[Depends(security.require_api_auth)],
)

share_router = APIRouter(
    prefix="/share/v1/watch-party",
    tags=["watch-party-share"],
    dependencies=[Depends(security.require_website_metadata_auth)],
)

_DURATION_MINUTES_RE = re.compile(r"(\d+)\s*(?:min|mins|minute|minutes|m)\b", re.IGNORECASE)
_DURATION_HOURS_MIN_RE = re.compile(r"(\d+)\s*h(?:ours?|rs?)?\s*(\d+)?\s*m?", re.IGNORECASE)
_runtime_lookup_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None


def set_runtime_lookup_fn(fn: Optional[Callable[[str], Optional[Dict[str, Any]]]]) -> None:
    """Register movie-only callback (e.g. `_get_engine().get_details`) without circular imports.

    Episode runtimes are intentionally NOT looked up here because `get_episodes()` only returns
    season/episode index lists without per-episode durations, and series-level runtime must never
    be substituted for an individual episode.
    """
    global _runtime_lookup_fn
    _runtime_lookup_fn = fn


def _raise_http(exc: WatchPartyError) -> None:
    detail: Dict[str, Any] = {"code": exc.code, "message": exc.message}
    if exc.extra:
        detail.update(exc.extra)
    raise HTTPException(
        status_code=exc.status_code,
        detail=detail,
        headers=exc.headers,
    ) from exc


def _resolve_caller_identity_key(request: Request) -> str:
    ident = security.resolve_ei_identity(request, require_account=False)
    return ident.scope_key


def _resolve_client_ip(request: Request) -> str:
    return security._guest_client_ip(request)


def _extract_duration_ms_from_details(details: Optional[Dict[str, Any]]) -> Optional[int]:
    if not isinstance(details, dict):
        return None
    subject = details.get("subject") if isinstance(details.get("subject"), dict) else details

    raw_ms = subject.get("duration_ms") or details.get("duration_ms")
    if isinstance(raw_ms, (int, float)) and not isinstance(raw_ms, bool) and raw_ms > 0:
        return int(raw_ms)

    raw_sec = subject.get("duration_sec") or details.get("duration_sec")
    if isinstance(raw_sec, (int, float)) and not isinstance(raw_sec, bool) and raw_sec > 0:
        return int(raw_sec * 1000)

    raw_dur = subject.get("duration") if subject.get("duration") is not None else details.get("duration")
    if isinstance(raw_dur, (int, float)) and not isinstance(raw_dur, bool) and raw_dur > 0:
        # MovieBox details return duration in seconds.
        return int(raw_dur * 1000)
    if isinstance(raw_dur, str):
        text = raw_dur.strip()
        if text.isdigit():
            val = int(text)
            return val * 1000 if val > 0 else None
        hm = _DURATION_HOURS_MIN_RE.search(text)
        if hm and ("h" in text.lower()):
            hours = int(hm.group(1))
            mins = int(hm.group(2) or 0)
            total_ms = (hours * 60 + mins) * 60 * 1000
            return total_ms if total_ms > 0 else None
        mm = _DURATION_MINUTES_RE.search(text)
        if mm:
            total_ms = int(mm.group(1)) * 60 * 1000
            return total_ms if total_ms > 0 else None
    return None


@router.post("/rooms", response_model=WatchPartyRoomResponse, status_code=201)
def create_watch_party_room(request: Request, payload: CreateWatchPartyRequest) -> WatchPartyRoomResponse:
    repo = get_watch_party_repository()
    identity_key = _resolve_caller_identity_key(request)
    now_ms = repo.now_ms()
    try:
        validated = repo.validate_create_inputs(
            party_name=payload.party_name,
            content_type=payload.content_type,
            provider_id=payload.provider_id,
            subject_id=payload.subject_id,
            season_number=payload.season_number,
            episode_number=payload.episode_number,
            content_title=payload.content_title,
            episode_title=payload.episode_title,
            poster_url=payload.poster_url,
            backdrop_url=payload.backdrop_url,
            release_year=payload.release_year,
            canonical_duration_ms=payload.canonical_duration_ms,
            start_mode=payload.start_mode,
            scheduled_start_at_ms=payload.scheduled_start_at_ms,
            passcode=payload.passcode,
            host_alias=payload.alias if payload.alias is not None else payload.host_alias,
            now_ms=now_ms,
        )
        validated["queue"] = repo.validate_queue(validated, payload.queue)
    except WatchPartyError as exc:
        _raise_http(exc)

    # Best-effort canonical runtime lookup strictly BEFORE opening any SQLite transaction.
    backend_duration_ms: Optional[int] = None
    if (
        validated["provider_id"] in ("moviebox", "canonical")
        and validated["content_type"] == "movie"
        and _runtime_lookup_fn is not None
    ):
        try:
            details = _runtime_lookup_fn(validated["subject_id"])
            backend_duration_ms = _extract_duration_ms_from_details(details)
        except Exception as exc:
            logger.debug("watch_party runtime lookup failed for %s: %s", validated["subject_id"], type(exc).__name__)
            backend_duration_ms = None

    create_now_ms = repo.now_ms()
    try:
        return repo.create_room(
            host_identity_key=identity_key,
            validated=validated,
            backend_duration_ms=backend_duration_ms,
            now_ms=create_now_ms,
        )
    except WatchPartyError as exc:
        _raise_http(exc)


@router.get("/rooms/my-active", response_model=MyActiveRoomsResponse)
def list_my_active_rooms(request: Request) -> MyActiveRoomsResponse:
    repo = get_watch_party_repository()
    identity_key = _resolve_caller_identity_key(request)
    rooms = repo.get_my_active_rooms(identity_key=identity_key)
    return MyActiveRoomsResponse(rooms=rooms, server_time_ms=repo.now_ms())


@router.get("/rooms/history", response_model=MyWatchPartyHistoryResponse)
def list_my_watch_party_history(
    request: Request,
    limit: int = Query(default=15, ge=1, le=50),
    cursor: Optional[str] = Query(default=None),
) -> MyWatchPartyHistoryResponse:
    repo = get_watch_party_repository()
    identity_key = _resolve_caller_identity_key(request)
    try:
        return repo.get_my_history_rooms(
            identity_key=identity_key,
            limit=limit,
            cursor=cursor,
        )
    except WatchPartyError as exc:
        _raise_http(exc)


@router.get("/rooms/{invite_token}", response_model=WatchPartyRoomResponse)
def get_watch_party_preview(invite_token: str, request: Request) -> WatchPartyRoomResponse:
    repo = get_watch_party_repository()
    identity_key = _resolve_caller_identity_key(request)
    try:
        return repo.get_room_preview(invite_token=invite_token, caller_identity_key=identity_key)
    except WatchPartyError as exc:
        _raise_http(exc)


@router.post("/rooms/{invite_token}/join", response_model=WatchPartyRoomResponse)
def join_watch_party_room(
    invite_token: str,
    payload: JoinWatchPartyRequest,
    request: Request,
) -> WatchPartyRoomResponse:
    repo = get_watch_party_repository()
    identity_key = _resolve_caller_identity_key(request)
    client_ip = _resolve_client_ip(request)
    try:
        return repo.join_room(
            invite_token=invite_token,
            caller_identity_key=identity_key,
            client_ip=client_ip,
            alias=payload.alias,
            passcode=payload.passcode,
        )
    except WatchPartyError as exc:
        _raise_http(exc)


@router.post("/rooms/{invite_token}/verify-passcode", response_model=VerifyPasscodeResponse)
def verify_watch_party_passcode(
    invite_token: str,
    payload: VerifyPasscodeRequest,
    request: Request,
) -> VerifyPasscodeResponse:
    repo = get_watch_party_repository()
    identity_key = _resolve_caller_identity_key(request)
    client_ip = _resolve_client_ip(request)
    try:
        valid = repo.verify_room_passcode(
            invite_token=invite_token,
            passcode=payload.passcode,
            caller_identity_key=identity_key,
            client_ip=client_ip,
        )
        return VerifyPasscodeResponse(valid=valid)
    except WatchPartyError as exc:
        _raise_http(exc)


@router.get("/rooms/{invite_token}/state", response_model=WatchPartyRoomResponse)
def get_watch_party_state(invite_token: str, request: Request) -> WatchPartyRoomResponse:
    repo = get_watch_party_repository()
    identity_key = _resolve_caller_identity_key(request)
    try:
        return repo.get_room_state(invite_token=invite_token, caller_identity_key=identity_key)
    except WatchPartyError as exc:
        _raise_http(exc)


@router.post("/rooms/{invite_token}/heartbeat", response_model=WatchPartyRoomResponse)
def watch_party_heartbeat(
    invite_token: str,
    payload: HeartbeatRequest,
    request: Request,
) -> WatchPartyRoomResponse:
    repo = get_watch_party_repository()
    identity_key = _resolve_caller_identity_key(request)
    try:
        return repo.heartbeat(
            invite_token=invite_token,
            caller_identity_key=identity_key,
            reported_duration_ms=payload.reported_duration_ms,
            session_id=payload.session_id,
            queue_position=payload.queue_position,
        )
    except WatchPartyError as exc:
        _raise_http(exc)


@router.put("/rooms/{invite_token}/queue", response_model=WatchPartyRoomResponse)
def update_watch_party_queue(invite_token: str, payload: QueueUpdateRequest, request: Request) -> WatchPartyRoomResponse:
    try:
        return get_watch_party_repository().change_queue(
            invite_token=invite_token, host_identity=_resolve_caller_identity_key(request),
            expected_revision=payload.expected_revision, items=payload.queue, session_id=payload.session_id,
        )
    except WatchPartyError as exc:
        _raise_http(exc)


@router.post("/rooms/{invite_token}/queue/advance", response_model=WatchPartyRoomResponse)
def advance_watch_party_queue(invite_token: str, payload: QueueAdvanceRequest, request: Request) -> WatchPartyRoomResponse:
    try:
        return get_watch_party_repository().change_queue(
            invite_token=invite_token, host_identity=_resolve_caller_identity_key(request),
            expected_revision=payload.expected_revision, items=None, session_id=payload.session_id,
        )
    except WatchPartyError as exc:
        _raise_http(exc)


@router.post("/rooms/{invite_token}/leave", response_model=WatchPartyRoomResponse)
def leave_watch_party_room(
    invite_token: str,
    request: Request,
    payload: Optional[LeaveWatchPartyRequest] = Body(default=None),
) -> WatchPartyRoomResponse:
    repo = get_watch_party_repository()
    identity_key = _resolve_caller_identity_key(request)
    try:
        return repo.leave_room(
            invite_token=invite_token,
            caller_identity_key=identity_key,
            session_id=payload.session_id if payload is not None else None,
        )
    except WatchPartyError as exc:
        _raise_http(exc)


@router.post("/rooms/{invite_token}/cancel", response_model=WatchPartyRoomResponse)
def cancel_watch_party_room(invite_token: str, request: Request) -> WatchPartyRoomResponse:
    repo = get_watch_party_repository()
    identity_key = _resolve_caller_identity_key(request)
    try:
        return repo.cancel_room(invite_token=invite_token, caller_identity_key=identity_key)
    except WatchPartyError as exc:
        _raise_http(exc)


@router.post("/rooms/{invite_token}/reactions", response_model=WatchPartyReactionEvent, status_code=201)
def send_watch_party_reaction(
    invite_token: str,
    payload: SendReactionRequest,
    request: Request,
) -> WatchPartyReactionEvent:
    repo = get_watch_party_repository()
    identity_key = _resolve_caller_identity_key(request)
    try:
        return repo.send_reaction(
            invite_token=invite_token,
            caller_identity_key=identity_key,
            reaction_id=payload.reaction_id,
            session_id=payload.session_id,
        )
    except WatchPartyError as exc:
        _raise_http(exc)


@router.get("/rooms/{invite_token}/reactions", response_model=WatchPartyReactionsResponse)
def list_watch_party_reactions(
    invite_token: str,
    request: Request,
    after_id: Optional[int] = Query(default=None, ge=0),
    since_ms: Optional[int] = Query(default=None, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    session_id: Optional[str] = Query(default=None),
) -> WatchPartyReactionsResponse:
    repo = get_watch_party_repository()
    identity_key = _resolve_caller_identity_key(request)
    try:
        return repo.list_reactions(
            invite_token=invite_token,
            caller_identity_key=identity_key,
            after_id=after_id,
            since_ms=since_ms,
            limit=limit,
            session_id=session_id,
        )
    except WatchPartyError as exc:
        _raise_http(exc)


@router.get("/rooms/{invite_token}/reactions/stream")
async def stream_watch_party_reactions(
    invite_token: str,
    request: Request,
    after_id: Optional[int] = Query(default=None, ge=0),
    session_id: Optional[str] = Query(default=None),
) -> StreamingResponse:
    repo = get_watch_party_repository()
    identity_key = _resolve_caller_identity_key(request)
    try:
        room_id, room_state, latest_event_id, server_time_ms = await asyncio.to_thread(
            repo.check_reaction_stream_access,
            invite_token=invite_token,
            caller_identity_key=identity_key,
            session_id=session_id,
        )
    except WatchPartyError as exc:
        _raise_http(exc)

    has_replay_backlog = after_id is not None and int(after_id) > 0 and int(after_id) < latest_event_id
    start_cursor = int(after_id) if (after_id is not None and int(after_id) > 0) else latest_event_id

    async def _event_generator():
        loop = asyncio.get_running_loop()
        event = asyncio.Event()
        repo.register_reaction_waiter(room_id, loop, event)
        cursor = start_cursor
        needs_poll = has_replay_backlog
        last_db_check = loop.time()
        periodic_db_check_sec = 30.0
        try:
            ready_payload = json.dumps(
                {
                    "latest_event_id": latest_event_id,
                    "room_state": room_state,
                    "server_time_ms": server_time_ms,
                }
            )
            yield f"event: ready\ndata: {ready_payload}\n\n"
            if room_state != "LIVE":
                ended_payload = json.dumps(
                    {"room_state": room_state, "code": room_state, "server_time_ms": server_time_ms}
                )
                yield f"event: room_ended\ndata: {ended_payload}\n\n"
                return

            # Close the race window between check_reaction_stream_access and register_reaction_waiter
            # with a zero-DB in-memory ring check when there is no SQLite replay backlog.
            if not has_replay_backlog:
                init_frames, init_ended = repo.try_read_reaction_frames_fast(
                    room_id=room_id,
                    caller_identity_key=identity_key,
                    session_id=session_id,
                    after_id=cursor,
                )
                if init_ended is not None:
                    ended_payload = json.dumps(
                        {"room_state": init_ended, "code": init_ended, "server_time_ms": repo.now_ms()}
                    )
                    yield f"event: room_ended\ndata: {ended_payload}\n\n"
                    return
                if init_frames is None:
                    # Ring buffer could not satisfy cursor (e.g., cold ring or eviction gap);
                    # fall back immediately to SQLite replay instead of waiting for keepalive timeout.
                    needs_poll = True
                elif init_frames:
                    for ev_id, frame in init_frames:
                        yield frame
                        if ev_id > cursor:
                            cursor = ev_id

            deadline = loop.time() + 300.0
            while loop.time() < deadline:
                if await request.is_disconnected():
                    break
                if needs_poll:
                    event.clear()
                    needs_poll = False
                    db_check_due = (loop.time() - last_db_check) >= periodic_db_check_sec
                    # Fast-path: check in-memory pre-serialized reaction ring buffer before touching SQLite,
                    # unless a periodic authoritative DB check is due.
                    fast_frames, fast_ended = repo.try_read_reaction_frames_fast(
                        room_id=room_id,
                        caller_identity_key=identity_key,
                        session_id=session_id,
                        after_id=cursor,
                    )
                    if fast_ended is not None:
                        ended_payload = json.dumps(
                            {"room_state": fast_ended, "code": fast_ended, "server_time_ms": repo.now_ms()}
                        )
                        yield f"event: room_ended\ndata: {ended_payload}\n\n"
                        break
                    if fast_frames is not None and not db_check_due:
                        for ev_id, frame in fast_frames:
                            yield frame
                            if ev_id > cursor:
                                cursor = ev_id
                    else:
                        try:
                            page = await asyncio.to_thread(
                                repo.list_reactions,
                                invite_token=invite_token,
                                caller_identity_key=identity_key,
                                after_id=cursor,
                                limit=50,
                                session_id=session_id,
                                include_from_zero=True,
                            )
                            last_db_check = loop.time()
                        except WatchPartyError as exc:
                            ended_payload = json.dumps(
                                {"room_state": exc.code, "code": exc.code, "server_time_ms": repo.now_ms()}
                            )
                            yield f"event: room_ended\ndata: {ended_payload}\n\n"
                            break

                        for item in page.events:
                            yield f"id: {item.event_id}\nevent: reaction\ndata: {item.model_dump_json()}\n\n"
                            if item.event_id > cursor:
                                cursor = item.event_id

                        if page.room_state != "LIVE":
                            ended_payload = json.dumps(
                                {
                                    "room_state": page.room_state,
                                    "code": page.room_state,
                                    "server_time_ms": page.server_time_ms,
                                }
                            )
                            yield f"event: room_ended\ndata: {ended_payload}\n\n"
                            break

                        # Drain reaction replay backlogs immediately without waiting for the 15s keepalive timeout
                        if len(page.events) >= 50 and cursor < page.latest_event_id:
                            needs_poll = True
                            continue

                remaining = max(0.1, min(15.0, deadline - loop.time()))
                try:
                    await asyncio.wait_for(event.wait(), timeout=remaining)
                    needs_poll = True
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        break
                    fast_frames_ka, fast_ended_ka = repo.try_read_reaction_frames_fast(
                        room_id=room_id,
                        caller_identity_key=identity_key,
                        session_id=session_id,
                        after_id=cursor,
                    )
                    if fast_ended_ka is not None:
                        ended_payload = json.dumps(
                            {"room_state": fast_ended_ka, "code": fast_ended_ka, "server_time_ms": repo.now_ms()}
                        )
                        yield f"event: room_ended\ndata: {ended_payload}\n\n"
                        break
                    if fast_frames_ka:
                        for ev_id, frame in fast_frames_ka:
                            yield frame
                            if ev_id > cursor:
                                cursor = ev_id
                    yield ": keepalive\n\n"
                    if fast_frames_ka is None or (loop.time() - last_db_check) >= periodic_db_check_sec:
                        needs_poll = True
        finally:
            repo.unregister_reaction_waiter(room_id, loop, event)

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@share_router.get("/{invite_token}", response_model=WatchPartyShareMetadataResponse)
def get_watch_party_share_metadata(invite_token: str) -> WatchPartyShareMetadataResponse:
    repo = get_watch_party_repository()
    try:
        return repo.get_share_metadata(invite_token=invite_token)
    except WatchPartyError as exc:
        if exc.code == "room_expired":
            raise HTTPException(
                status_code=410,
                detail={"code": "room_expired", "message": "This watch party has expired."},
            ) from exc
        if exc.code == "room_not_found":
            raise HTTPException(
                status_code=404,
                detail={"code": "room_not_found", "message": "Watch party not found."},
            ) from exc
        _raise_http(exc)
