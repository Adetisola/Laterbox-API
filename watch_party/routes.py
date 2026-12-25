"""FastAPI routes for Laterbox Watch Party V1 (mobile + website share metadata)."""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Dict, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request

import security
from watch_party.models import (
    CreateWatchPartyRequest,
    HeartbeatRequest,
    JoinWatchPartyRequest,
    LeaveWatchPartyRequest,
    MyActiveRoomsResponse,
    MyWatchPartyHistoryResponse,
    VerifyPasscodeRequest,
    VerifyPasscodeResponse,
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
    """Register callback (e.g. `_get_engine().get_details`) without circular imports."""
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

    try:
        return repo.create_room(
            host_identity_key=identity_key,
            validated=validated,
            backend_duration_ms=backend_duration_ms,
            now_ms=now_ms,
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
