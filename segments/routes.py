"""FastAPI routes for lazy, normalized playback segment timestamp retrieval."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query, Response

import security
from segments.models import SegmentsResponse
from segments.resolver import resolve_segments_for_title

router = APIRouter(prefix="/api", tags=["segments"])


@router.get(
    "/segments/{subject_id}",
    dependencies=[Depends(security.require_api_auth)],
    response_model=SegmentsResponse,
)
def get_playback_segments(
    subject_id: str,
    response: Response,
    se: int = Query(0, ge=0, le=200),
    ep: int = Query(0, ge=0, le=2000),
    season: Optional[int] = Query(None, ge=0, le=200),
    episode: Optional[int] = Query(None, ge=0, le=2000),
    duration_ms: Optional[int] = Query(None, ge=0, le=86_400_000),
    imdb_id: Optional[str] = Query(None, max_length=32),
) -> SegmentsResponse:
    import api as api_module

    clean_id = security.validate_subject_id(subject_id)
    effective_season = season if season is not None else se
    effective_episode = episode if episode is not None else ep
    engine = api_module._get_engine()

    result = resolve_segments_for_title(
        subject_id=clean_id,
        season=effective_season,
        episode=effective_episode,
        stream_duration_ms=duration_ms,
        imdb_id_override=imdb_id,
        details_fetcher=engine.get_details,
        stream_marker_fetcher=engine.get_playback_markers,
    )
    if getattr(result, "_had_transient_error", False):
        response.headers["Cache-Control"] = "no-store"
    else:
        response.headers["Cache-Control"] = "private, max-age=300, stale-while-revalidate=600"
    return result
