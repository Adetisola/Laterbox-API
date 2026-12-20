"""FastAPI endpoints for Experience Intelligence 2.0 and Control Centre Gateway monitoring."""

from __future__ import annotations

import copy
import logging
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Query, Request

import security
from config import auth as config_auth
from config.models import AdminPrincipal
from ei import media_understanding, recommendations, user_understanding
from ei.models import (
    AccountSyncPullResponse,
    AccountSyncPushRequest,
    AccountSyncPushResponse,
    AssistantEiContextRequest,
    AssistantEiContextResponse,
    LinkGuestRequest,
    MediaAnalyzeRequest,
    MediaAnalyzeResponse,
    MediaCatalogueItemInput,
    RecommendationRequestV2,
    RecommendationResponseV2,
    SignalBatchPushRequest,
    SignalBatchPushResponse,
    UnderstandingRefreshRequest,
)
from ei.repository import EiPersistenceError, get_ei_repository
from gateway import get_model_gateway

logger = logging.getLogger("laterbox_ei.routes")
router = APIRouter(prefix="/ei/v2", tags=["experience-intelligence"])
admin_router = APIRouter(prefix="/config/v1/admin/ei", tags=["remote-config-admin"])


@contextmanager
def _translate_persistence_errors() -> Iterator[None]:
    from firestore_telemetry import (
        get_firestore_quota_retry_after,
        is_firestore_quota_error,
        trip_firestore_quota_breaker,
    )

    retry_after = get_firestore_quota_retry_after(record_short_circuit=True)
    if retry_after > 0:
        raise HTTPException(
            status_code=429,
            detail={
                "code": "firestore_quota_exceeded",
                "message": "Experience Intelligence persistence is temporarily throttled due to Firestore quota.",
                "retry_after_seconds": retry_after,
            },
            headers={"Retry-After": str(retry_after)},
        )
    try:
        yield
    except EiPersistenceError as exc:
        if is_firestore_quota_error(exc):
            backoff = trip_firestore_quota_breaker(repository="ei_v2", collection="ei_v2")
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "firestore_quota_exceeded",
                    "message": "Experience Intelligence persistence is temporarily throttled due to Firestore quota.",
                    "retry_after_seconds": backoff,
                },
                headers={"Retry-After": str(backoff)},
            ) from exc
        cause_name = type(exc.__cause__).__name__ if exc.__cause__ is not None else type(exc).__name__
        logger.warning("EI v2 persistence error (%s)", cause_name)
        raise HTTPException(
            status_code=503,
            detail={
                "code": "ei_persistence_unavailable",
                "message": "Experience Intelligence persistence is temporarily unavailable.",
            },
        ) from exc


@router.post("/signals/batch", dependencies=[Depends(security.require_api_auth)])
async def post_signals_batch(
    request: Request,
    body: SignalBatchPushRequest,
) -> SignalBatchPushResponse:
    identity = security.resolve_ei_identity(request)
    repo = get_ei_repository()
    with _translate_persistence_errors():
        accepted, deduped, newly_accepted = repo.ingest_signals(identity.scope_key, body.events)

        synthesized_cloud = False
        if body.refreshProfile:
            profile, synthesized_cloud = await user_understanding.synthesize_user_understanding(
                identity.scope_key,
                new_events=newly_accepted,
                seed_profile=body.seedProfile,
                use_cloud_model=True,
            )
        else:
            profile, synthesized_cloud = await user_understanding.synthesize_user_understanding(
                identity.scope_key,
                new_events=newly_accepted,
                seed_profile=body.seedProfile,
                use_cloud_model=False,
            )

    return SignalBatchPushResponse(
        scopeKey=identity.scope_key,
        acceptedCount=accepted,
        deduplicatedCount=deduped,
        profileVersion=profile.profileVersion,
        synthesizedWithCloudModel=synthesized_cloud,
        profile=profile,
    )


@router.get("/understanding/profile", dependencies=[Depends(security.require_api_auth)])
def get_understanding_profile(request: Request) -> Dict[str, Any]:
    identity = security.resolve_ei_identity(request)
    repo = get_ei_repository()
    with _translate_persistence_errors():
        profile = repo.get_profile(identity.scope_key)
    return {
        "scopeKey": identity.scope_key,
        "authKind": identity.auth_kind,
        "exists": profile is not None,
        "profile": profile.model_dump(mode="json") if profile is not None else None,
    }


@router.post("/understanding/refresh", dependencies=[Depends(security.require_api_auth)])
async def post_understanding_refresh(
    request: Request,
    body: UnderstandingRefreshRequest,
) -> Dict[str, Any]:
    identity = security.resolve_ei_identity(request)
    with _translate_persistence_errors():
        profile, cloud_used = await user_understanding.synthesize_user_understanding(
            identity.scope_key,
            new_events=[],
            seed_profile=body.seedProfile,
            use_cloud_model=True,
        )
    return {
        "scopeKey": identity.scope_key,
        "synthesizedWithCloudModel": cloud_used,
        "profile": profile.model_dump(mode="json"),
    }


@router.post("/media/analyze", dependencies=[Depends(security.require_api_auth)])
async def post_media_analyze(body: MediaAnalyzeRequest) -> MediaAnalyzeResponse:
    with _translate_persistence_errors():
        return await media_understanding.analyze_media_batch(
            body.items,
            force_refresh=body.forceRefresh,
            use_cloud_enrichment=body.useCloudEnrichment,
        )


@router.get("/media/profile/{media_key}", dependencies=[Depends(security.require_api_auth)])
def get_media_profile_by_key(media_key: str) -> Dict[str, Any]:
    clean = (media_key or "").strip()
    if not clean or len(clean) > 160:
        raise HTTPException(status_code=400, detail="Invalid media_key")
    with _translate_persistence_errors():
        prof = get_ei_repository().get_media_profile(clean)
    return {
        "mediaKey": clean,
        "exists": prof is not None,
        "profile": prof.model_dump(mode="json") if prof is not None else None,
    }


@router.post("/recommendations", dependencies=[Depends(security.require_api_auth)])
async def post_recommendations_v2(
    request: Request,
    body: RecommendationRequestV2,
) -> RecommendationResponseV2:
    identity = security.resolve_ei_identity(request)
    with _translate_persistence_errors():
        return await recommendations.compute_recommendations_v2(identity.scope_key, body)


@router.post("/sync/push", dependencies=[Depends(security.require_api_auth)])
async def post_sync_push(
    request: Request,
    body: AccountSyncPushRequest,
) -> AccountSyncPushResponse:
    identity = security.resolve_ei_identity(request)
    repo = get_ei_repository()
    with _translate_persistence_errors():
        if body.operationId:
            try:
                applied_items, cursor_ms = repo.upsert_sync_items(
                    identity.scope_key,
                    body.items,
                    operation_id=body.operationId,
                )
            except TypeError:
                applied_items, cursor_ms = repo.upsert_sync_items(identity.scope_key, body.items)
        else:
            applied_items, cursor_ms = repo.upsert_sync_items(identity.scope_key, body.items)
        accepted_signals, _, newly = repo.ingest_signals(identity.scope_key, body.events)

        profile, _ = await user_understanding.synthesize_user_understanding(
            identity.scope_key,
            new_events=newly,
            seed_profile=body.localProfileSnapshot,
            use_cloud_model=len(newly) >= 3,
        )
    return AccountSyncPushResponse(
        scopeKey=identity.scope_key,
        serverCursorMs=cursor_ms,
        appliedItems=applied_items,
        acceptedSignals=accepted_signals,
        profileVersion=profile.profileVersion,
        profile=profile,
    )


@router.get("/sync/pull", dependencies=[Depends(security.require_api_auth)])
def get_sync_pull(
    request: Request,
    sinceMs: int = Query(default=0, ge=0),
    limit: int = Query(default=400, ge=1, le=500),
    cursorToken: Optional[str] = Query(default=None),
) -> AccountSyncPullResponse:
    identity = security.resolve_ei_identity(request)
    repo = get_ei_repository()
    with _translate_persistence_errors():
        if hasattr(repo, "pull_sync_items_paginated"):
            items, cursor_ms, has_more, next_token = repo.pull_sync_items_paginated(
                identity.scope_key,
                since_ms=sinceMs,
                limit=limit,
                cursor_token=cursorToken,
            )
        else:
            items, cursor_ms, has_more = repo.pull_sync_items(
                identity.scope_key,
                since_ms=sinceMs,
                limit=limit,
            )
            next_token = None
        profile = repo.get_profile(identity.scope_key)
    if profile is None:
        from ei.models import CloudUserProfile

        profile = CloudUserProfile(scopeKey=identity.scope_key)
    return AccountSyncPullResponse(
        scopeKey=identity.scope_key,
        serverCursorMs=cursor_ms,
        nextCursorToken=next_token,
        profileVersion=profile.profileVersion,
        profile=profile,
        items=items,
        hasMore=has_more,
    )


@router.post("/sync/link-guest", dependencies=[Depends(security.require_api_auth)])
async def post_sync_link_guest(
    request: Request,
    body: LinkGuestRequest,
) -> Dict[str, Any]:
    _ = body
    account_identity = security.resolve_ei_identity(request, require_account=True)
    guest_header = request.headers.get("x-laterbox-guest-token", "").strip()
    if not guest_header:
        raise HTTPException(
            status_code=400,
            detail={"code": "guest_token_required", "message": "X-Laterbox-Guest-Token is required to link guest data."},
        )
    guest_claims = security.verify_firebase_guest_id_token(guest_header)
    guest_uid = str(guest_claims.get("uid") or guest_claims.get("sub") or "").strip()
    guest_scope = f"guest:{guest_uid}"

    repo = get_ei_repository()
    with _translate_persistence_errors():
        guest_prof = repo.get_profile(guest_scope)
        move_stats = repo.link_guest_to_account(guest_scope, account_identity.scope_key)
        merged_profile, _ = await user_understanding.synthesize_user_understanding(
            account_identity.scope_key,
            new_events=[],
            seed_profile=guest_prof,
            use_cloud_model=False,
        )
        v3_stats: Dict[str, Any] = {}
        try:
            from ei.v3_repository import get_ei_v3_repository

            v3_stats = get_ei_v3_repository().link_guest_to_account_v3(
                guest_scope,
                account_identity.scope_key,
            )
        except Exception:
            v3_stats = {}
    return {
        "linked": True,
        "guestScopeKey": guest_scope,
        "accountScopeKey": account_identity.scope_key,
        "movedSignals": move_stats.get("movedSignals", 0),
        "movedSyncItems": move_stats.get("movedSyncItems", 0),
        "profileVersion": merged_profile.profileVersion,
        "v3Linked": v3_stats,
    }


@router.delete("/account/data", dependencies=[Depends(security.require_api_auth)])
def delete_account_cloud_ei_data(request: Request) -> Dict[str, Any]:
    identity = security.resolve_ei_identity(request)
    with _translate_persistence_errors():
        deleted = get_ei_repository().delete_scope_data(identity.scope_key)
    return {"deleted": deleted, "scopeKey": identity.scope_key}


@router.post("/assistant/context", dependencies=[Depends(security.require_api_auth)])
def post_assistant_context(
    request: Request,
    body: AssistantEiContextRequest,
) -> AssistantEiContextResponse:
    identity = security.resolve_ei_identity(request)
    with _translate_persistence_errors():
        ctx = user_understanding.build_controlled_assistant_context(
            identity.scope_key,
            personal_context_enabled=body.personalContextEnabled,
            remote_intelligence_enabled=body.remoteIntelligenceEnabled,
            max_items=body.maxItems,
        )
    return AssistantEiContextResponse(**ctx)


# ---------------------------------------------------------------------------
# Internal Control Centre Monitoring (NEVER exposes API keys or personal profiles)
# ---------------------------------------------------------------------------


_ADMIN_EI_OVERVIEW_CACHE_LOCK = threading.Lock()
_ADMIN_EI_OVERVIEW_CACHE: Optional[Tuple[float, int, Dict[str, Any]]] = None
_ADMIN_EI_OVERVIEW_CACHE_TTL_SEC = 60.0


def invalidate_admin_ei_overview_cache() -> None:
    global _ADMIN_EI_OVERVIEW_CACHE
    with _ADMIN_EI_OVERVIEW_CACHE_LOCK:
        _ADMIN_EI_OVERVIEW_CACHE = None


@admin_router.get("/overview")
def get_admin_ei_overview(
    refresh: int = Query(default=0, ge=0, le=1),
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
) -> Dict[str, Any]:
    global _ADMIN_EI_OVERVIEW_CACHE
    from ei.v3_repository import get_ei_v3_repository

    repo_v3 = get_ei_v3_repository()
    repo_id = id(repo_v3)
    now = time.monotonic()
    if refresh == 0:
        with _ADMIN_EI_OVERVIEW_CACHE_LOCK:
            if (
                _ADMIN_EI_OVERVIEW_CACHE is not None
                and _ADMIN_EI_OVERVIEW_CACHE[1] == repo_id
                and now < _ADMIN_EI_OVERVIEW_CACHE[0]
            ):
                return copy.deepcopy(_ADMIN_EI_OVERVIEW_CACHE[2])

    gateway_metrics = get_model_gateway().get_metrics_snapshot()
    ei_stats = get_ei_repository().get_operational_stats()
    ei_v3_stats = repo_v3.get_operational_stats()
    # Use already-warm in-memory catalog shards only; NEVER trigger a cold 8-shard
    # subcollection full scan for admin monitoring (avoids 1,600+ reads & 504 timeouts).
    with repo_v3._lock:
        all_recs = [
            rec
            for shard in repo_v3._catalog_shards.values()
            for rec in shard.records.values()
        ]
        metrics_vals = list(repo_v3._metrics_by_scope.values())
        events_lists = [
            list(bucket.values()) if isinstance(bucket, dict) else list(bucket)
            for bucket in repo_v3._events_by_scope.values()
        ]
    if all_recs:
        orig_known = sum(1 for r in all_recs if bool(r.originalLanguageCode))
        country_known = sum(1 for r in all_recs if bool(r.productionCountries))
        cluster_known = sum(1 for r in all_recs if bool(r.cinemaIndustryClusters))
        ei_v3_stats["regionalCoverage"] = {
            "totalCatalogRecords": len(all_recs),
            "originalLanguageKnown": orig_known,
            "productionCountriesKnown": country_known,
            "cinemaClusterKnown": cluster_known,
            "coveragePct": round((orig_known / len(all_recs)) * 100.0, 1),
        }
    if metrics_vals:
        imp = sum(m.impressions for m in metrics_vals)
        opn = sum(m.opens for m in metrics_vals)
        dis = sum(m.dismissals for m in metrics_vals)
        cmp_ = sum(m.completions for m in metrics_vals)
        ei_v3_stats["aggregateQuality"] = {
            "activeScopesSampled": len(metrics_vals),
            "impressions": imp,
            "opens": opn,
            "dismissals": dis,
            "completions": cmp_,
            "openRate": round(opn / imp, 4) if imp > 0 else None,
            "completionRate": round(cmp_ / imp, 4) if imp > 0 else None,
        }
    ei_v3_stats["telemetryScope"] = "warm_worker_cache"
    title_likes = 0
    title_dislikes = 0
    episode_likes = 0
    episode_dislikes = 0
    scopes_with_reactions = 0
    for ev_list in events_lists:
        scope_has_reaction = False
        for ev in ev_list:
            sig = getattr(ev, "signalType", "")
            if sig == "TITLE_LIKE":
                title_likes += 1
                scope_has_reaction = True
            elif sig == "TITLE_DISLIKE":
                title_dislikes += 1
                scope_has_reaction = True
            elif sig == "EPISODE_LIKE":
                episode_likes += 1
                scope_has_reaction = True
            elif sig == "EPISODE_DISLIKE":
                episode_dislikes += 1
                scope_has_reaction = True
        if scope_has_reaction:
            scopes_with_reactions += 1
    ei_v3_stats["reactionCounts"] = {
        "titleLikes": title_likes,
        "titleDislikes": title_dislikes,
        "episodeLikes": episode_likes,
        "episodeDislikes": episode_dislikes,
        "total": title_likes + title_dislikes + episode_likes + episode_dislikes,
        "scopesWithReactions": scopes_with_reactions,
    }
    payload = {
        "gateway": gateway_metrics,
        "experienceIntelligence": ei_stats,
        "experienceIntelligenceV3": ei_v3_stats,
    }
    with _ADMIN_EI_OVERVIEW_CACHE_LOCK:
        _ADMIN_EI_OVERVIEW_CACHE = (time.monotonic() + _ADMIN_EI_OVERVIEW_CACHE_TTL_SEC, repo_id, payload)
    return copy.deepcopy(payload)
