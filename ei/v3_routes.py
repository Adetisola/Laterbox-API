"""FastAPI router for Laterbox Experience Intelligence 3.0 (/ei/v3/*)."""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

from fastapi import APIRouter, Depends, HTTPException, Request

import security
from config import auth as config_auth
from config.models import AdminPrincipal
from ei import v3_composer, v3_ingestion, v3_understanding
from ei.repository import EiPersistenceError
from ei.v3_models import (
    AccountDataDeletionStatusV3,
    AdminCatalogSyncRequestV3,
    AdminCatalogSyncResponseV3,
    CatalogBatchResolveRequestV3,
    CatalogBatchResolveResponseV3,
    ComposeRequestV3,
    ComposeResponseV3,
    ConsentStateV3,
    ConsentUpdateRequestV3,
    ConsentResponseV3,
    FeedbackBatchRequestV3,
    FeedbackBatchResponseV3,
    HomepageRailItemV3,
    IngestBatchRequestV3,
    IngestBatchResponseV3,
    UnderstandingRefreshRequestV3,
    UnderstandingResponseV3,
)
from ei.v3_repository import get_ei_v3_repository
from gateway import get_model_gateway

logger = logging.getLogger("laterbox_ei.v3_routes")
router = APIRouter(prefix="/ei/v3", tags=["experience-intelligence-v3"])


@contextmanager
def _translate_v3_persistence_errors(*, allow_cached_reads: bool = False) -> Iterator[None]:
    from firestore_telemetry import (
        get_firestore_quota_retry_after,
        is_firestore_quota_error,
        trip_firestore_quota_breaker,
    )

    from storage.sqlite_firestore import is_sqlite_backend_enabled

    if not allow_cached_reads and not is_sqlite_backend_enabled():
        retry_after = get_firestore_quota_retry_after(record_short_circuit=True)
        if retry_after > 0:
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "firestore_quota_exceeded",
                    "message": "Experience Intelligence storage is temporarily throttled due to Firestore quota.",
                    "retry_after_seconds": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )
    try:
        yield
    except EiPersistenceError as exc:
        if is_firestore_quota_error(exc):
            backoff = trip_firestore_quota_breaker(repository="ei_v3", collection="ei_v3")
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "firestore_quota_exceeded",
                    "message": "Experience Intelligence storage is temporarily throttled due to Firestore quota.",
                    "retry_after_seconds": backoff,
                },
                headers={"Retry-After": str(backoff)},
            ) from exc
        cause_name = type(exc.__cause__).__name__ if exc.__cause__ is not None else type(exc).__name__
        logger.warning("EI v3 persistence error (%s): %s", cause_name, str(exc)[:160])
        raise HTTPException(
            status_code=503,
            detail={
                "code": "ei_v3_persistence_unavailable",
                "message": "Experience Intelligence storage is temporarily unavailable.",
            },
        ) from exc


@router.get("/consent", dependencies=[Depends(security.require_api_auth)])
def get_consent_v3(request: Request) -> ConsentStateV3:
    identity = security.resolve_ei_identity(request)
    with _translate_v3_persistence_errors():
        return get_ei_v3_repository().get_consent(identity.scope_key)


@router.post("/consent", dependencies=[Depends(security.require_api_auth)])
def update_consent_v3(request: Request, body: ConsentUpdateRequestV3) -> ConsentResponseV3:
    identity = security.resolve_ei_identity(request)
    with _translate_v3_persistence_errors():
        state, invalidated = get_ei_v3_repository().set_consent(identity.scope_key, body)
    return ConsentResponseV3(
        scopeKey=state.scopeKey,
        cloudPersonalizationConsent=state.cloudPersonalizationConsent,
        consentExplicitlySet=state.consentExplicitlySet,
        consentUpdatedAtMs=state.consentUpdatedAtMs,
        consentSource=state.consentSource,
        snapshotInvalidated=invalidated,
    )


@router.post("/ingest", dependencies=[Depends(security.require_api_auth)])
def post_ingest_v3(request: Request, body: IngestBatchRequestV3) -> IngestBatchResponseV3:
    """Fast decoupled behavioural event ingestion: validates, deduplicates, persists, marks dirty."""
    identity = security.resolve_ei_identity(request)
    policy = get_model_gateway().get_policy()
    if not policy.eiV3Enabled:
        raise HTTPException(status_code=503, detail={"code": "ei_v3_disabled", "message": "EI 3.0 is paused."})

    with _translate_v3_persistence_errors():
        repo = get_ei_v3_repository()
        consent = repo.get_consent(identity.scope_key)
        accepted, deduped, rejected, _, prof = repo.ingest_events(
            identity.scope_key,
            body.events,
            min_signals_for_refresh=policy.userUnderstandingMinSignalsForRefresh,
        )

    return IngestBatchResponseV3(
        scopeKey=identity.scope_key,
        consentActive=consent.cloudPersonalizationConsent,
        acceptedIds=accepted,
        deduplicatedIds=deduped,
        rejectedEvents=rejected,
        acceptedCount=len(accepted),
        deduplicatedCount=len(deduped),
        rejectedCount=len(rejected),
        profileDirty=prof.dirty,
        snapshotDirty=bool(accepted),
        dirtySignalCount=prof.dirtySignalCount,
        refreshRecommended=(
            consent.cloudPersonalizationConsent
            and prof.dirtySignalCount >= policy.userUnderstandingMinSignalsForRefresh
        ),
    )


@router.get("/understanding", dependencies=[Depends(security.require_api_auth)])
def get_understanding_v3(request: Request) -> UnderstandingResponseV3:
    identity = security.resolve_ei_identity(request)
    with _translate_v3_persistence_errors():
        repo = get_ei_v3_repository()
        consent = repo.get_consent(identity.scope_key)
        if not consent.cloudPersonalizationConsent:
            return UnderstandingResponseV3(
                scopeKey=identity.scope_key,
                consentActive=False,
                exists=False,
                refreshStatus="CONSENT_WITHDRAWN",
                profile=None,
            )
        prof = repo.get_profile(identity.scope_key)
    return UnderstandingResponseV3(
        scopeKey=identity.scope_key,
        consentActive=True,
        exists=prof is not None,
        refreshStatus="OK" if prof else "NOT_INITIALIZED",
        profile=prof,
    )


@router.post("/understanding/refresh", dependencies=[Depends(security.require_api_auth)])
async def refresh_understanding_v3(
    request: Request,
    body: UnderstandingRefreshRequestV3,
) -> UnderstandingResponseV3:
    identity = security.resolve_ei_identity(request)
    with _translate_v3_persistence_errors():
        repo = get_ei_v3_repository()
        consent = repo.get_consent(identity.scope_key)
        if not consent.cloudPersonalizationConsent:
            return UnderstandingResponseV3(
                scopeKey=identity.scope_key,
                consentActive=False,
                exists=False,
                synthesizedWithCloudModel=False,
                refreshStatus="CONSENT_WITHDRAWN",
                profile=None,
            )
        prof, used_cloud = await v3_understanding.synthesize_user_understanding_v3(
            identity.scope_key,
            force_cloud=body.forceCloudSynthesis,
            mode=body.reconstructionMode,
        )
    return UnderstandingResponseV3(
        scopeKey=identity.scope_key,
        consentActive=True,
        exists=True,
        synthesizedWithCloudModel=used_cloud,
        refreshStatus="SYNTHESIZED" if used_cloud else "ACCUMULATED",
        profile=prof,
    )


@router.post("/compose", dependencies=[Depends(security.require_api_auth)])
async def post_compose_v3(request: Request, body: ComposeRequestV3) -> ComposeResponseV3:
    identity = security.resolve_ei_identity(request)
    with _translate_v3_persistence_errors():
        result = await v3_composer.compose_homepage_v3(identity.scope_key, body)
    comp = result.composition
    strategy_counts: Dict[str, int] = {}
    item_counts: Dict[str, int] = {}
    for rail in comp.rails:
        strategy_counts[rail.strategy] = strategy_counts.get(rail.strategy, 0) + 1
        item_counts[rail.strategy] = item_counts.get(rail.strategy, 0) + len(rail.items)
    logger.info(
        "EI v3 compose status=%s personalized=%s cached=%s model=%s rail_counts=%s item_counts=%s",
        comp.refreshStatus, comp.personalized, result.servedFromCache, comp.usedCloudModel, strategy_counts, item_counts,
        extra={"compose_status": comp.refreshStatus, "rail_strategy_counts": strategy_counts, "rail_item_counts": item_counts},
    )
    return result


@router.post("/catalog/resolve", dependencies=[Depends(security.require_api_auth)])
def post_catalog_resolve_v3(request: Request, body: CatalogBatchResolveRequestV3) -> CatalogBatchResolveResponseV3:
    _ = security.resolve_ei_identity(request)
    clean_keys = [k.strip() for k in body.keys[:60] if k and k.strip()]
    if not clean_keys:
        return CatalogBatchResolveResponseV3()
    with _translate_v3_persistence_errors():
        resolved_recs = get_ei_v3_repository().resolve_catalog_records_batch(clean_keys)
    items: Dict[str, HomepageRailItemV3] = {}
    missing: list[str] = []
    for k in clean_keys:
        rec = resolved_recs.get(k)
        if rec is None:
            missing.append(k)
        else:
            items[k] = v3_composer._to_rail_item(rec, recommendation_id="")
    return CatalogBatchResolveResponseV3(items=items, missingKeys=missing)


@router.post("/feedback", dependencies=[Depends(security.require_api_auth)])
def post_feedback_v3(request: Request, body: FeedbackBatchRequestV3) -> FeedbackBatchResponseV3:
    identity = security.resolve_ei_identity(request)
    with _translate_v3_persistence_errors():
        repo = get_ei_v3_repository()
        consent = repo.get_consent(identity.scope_key)
        if not consent.cloudPersonalizationConsent:
            return FeedbackBatchResponseV3(scopeKey=identity.scope_key)
        accepted, deduped, _ = repo.ingest_feedback(identity.scope_key, body.events)
        profile_dirty = False
        if accepted:
            accepted_set = set(accepted)
            accepted_events = [ev for ev in body.events if ev.feedbackId in accepted_set]
            mutating_events = [
                ev
                for ev in accepted_events
                if ev.action in ("explicit_like", "explicit_dislike", "dismiss", "reaction_cleared", "unhide")
            ]
            # Passive card impressions must not dirty the user profile, force profile writes,
            # or bust the admin EI overview cache on every scroll event.
            engagement_events = [
                ev for ev in accepted_events if ev.action != "impression"
            ]
            if mutating_events:
                from ei.v3_models import UserUnderstandingProfileV3

                prof = repo.get_profile(identity.scope_key) or UserUnderstandingProfileV3(
                    scopeKey=identity.scope_key,
                    consentActive=True,
                )
                cat_map = repo.resolve_catalog_records_batch([ev.mediaKey for ev in mutating_events if ev.mediaKey])
                prev_neg_titles = {
                    k.removeprefix("title:")
                    for k in prof.negativePreferences.keys()
                    if k.startswith("title:")
                }
                updated_prof, titles_to_prune, titles_unhidden = v3_understanding.apply_feedback_events_to_profile_v3(
                    prof,
                    mutating_events,
                    catalog_by_key=cat_map,
                )
                has_reversal = (
                    any(ev.action in ("unhide", "reaction_cleared") for ev in mutating_events)
                    or bool(titles_unhidden & prev_neg_titles)
                )
                if has_reversal:
                    updated_prof.dirty = True
                profile_dirty = bool(updated_prof.dirty)
                repo.save_profile(identity.scope_key, updated_prof)
                if has_reversal and hasattr(repo, "invalidate_snapshot"):
                    repo.invalidate_snapshot(identity.scope_key)
                elif titles_to_prune and hasattr(repo, "prune_titles_from_snapshot"):
                    repo.prune_titles_from_snapshot(identity.scope_key, titles_to_prune)
                if hasattr(repo, "record_daily_reaction_rollup"):
                    for ev in mutating_events:
                        repo.record_daily_reaction_rollup(
                            identity.scope_key,
                            action=ev.action,
                            now_ms=ev.createdAtMs,
                        )
            elif engagement_events:
                prof = repo.get_profile(identity.scope_key)
                if prof is not None:
                    prof.dirty = True
                    profile_dirty = True
                    repo.save_profile(identity.scope_key, prof)
            if engagement_events:
                try:
                    from ei.routes import invalidate_admin_ei_overview_cache

                    invalidate_admin_ei_overview_cache()
                except Exception:
                    pass
    return FeedbackBatchResponseV3(
        scopeKey=identity.scope_key,
        acceptedIds=accepted,
        deduplicatedIds=deduped,
        acceptedCount=len(accepted),
        deduplicatedCount=len(deduped),
        profileDirty=profile_dirty,
    )


@router.get("/metrics", dependencies=[Depends(security.require_api_auth)])
def get_metrics_v3(request: Request) -> Dict[str, Any]:
    identity = security.resolve_ei_identity(request)
    with _translate_v3_persistence_errors():
        metrics = get_ei_v3_repository().get_evaluation_metrics(identity.scope_key)
    return {"scopeKey": identity.scope_key, "metrics": metrics.model_dump(mode="json")}


@router.delete("/account/data", dependencies=[Depends(security.require_api_auth)])
def delete_account_data_v3(request: Request) -> AccountDataDeletionStatusV3:
    identity = security.resolve_ei_identity(request)
    with _translate_v3_persistence_errors():
        status = get_ei_v3_repository().delete_account_data(identity.scope_key)
    if status.status != "COMPLETED":
        raise HTTPException(
            status_code=503,
            detail={
                "code": "account_data_deletion_incomplete",
                "message": "Account data deletion did not complete cleanly. Please retry.",
                "status": status.status,
                "retryable": True,
                "result": status.model_dump(mode="json"),
            },
        )
    return status


@router.post("/internal/cron")
async def post_internal_cron_v3(request: Request) -> Dict[str, Any]:
    """Protected bounded cron sweep for catalog ingestion, hydration, enrichment, embeddings, and stream checks."""
    import secrets

    cron_secret = os.environ.get("CRON_SECRET", "").strip()
    admin_tok = os.environ.get("MOVIEBOX_ADMIN_TOKEN", "").strip()
    auth_hdr = request.headers.get("authorization", "").strip()
    expected_tokens = [f"Bearer {tok}" for tok in (cron_secret, admin_tok) if tok]
    if not expected_tokens or not any(secrets.compare_digest(auth_hdr, exp) for exp in expected_tokens):
        raise HTTPException(status_code=403, detail="Forbidden")

    with _translate_v3_persistence_errors():
        sync_res = await v3_ingestion.run_catalog_sync_cycle(AdminCatalogSyncRequestV3())
    sqlite_prune = None
    try:
        from storage.sqlite_firestore import is_sqlite_backend_enabled

        if is_sqlite_backend_enabled():
            from storage.sqlite_firestore import get_sqlite_firestore_client

            sqlite_prune = await asyncio.to_thread(get_sqlite_firestore_client().prune_expired_docs)
    except Exception as exc:
        logger.debug("SQLite prune during EI cron skipped: %s", type(exc).__name__)
    return {
        "ok": True,
        "embeddedRecords": sync_res.embeddedCount,
        "sync": sync_res.model_dump(mode="json"),
        "stats": get_ei_v3_repository().get_operational_stats(),
        "sqlitePrune": sqlite_prune,
    }


@router.post("/admin/catalog/sync")
async def post_admin_catalog_sync_v3(
    body: Optional[AdminCatalogSyncRequestV3] = None,
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
) -> AdminCatalogSyncResponseV3:
    """Admin-triggered bounded resumable MovieBox catalog sweep, hydration, enrichment, embedding & stream verification."""
    with _translate_v3_persistence_errors():
        return await v3_ingestion.run_catalog_sync_cycle(body or AdminCatalogSyncRequestV3())


@router.get("/admin/catalog/status")
def get_admin_catalog_status_v3(
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
) -> Dict[str, Any]:
    """Returns unified canonical catalog coverage, cursor progress, provider availability, and error metrics."""
    from firestore_telemetry import get_firestore_quota_retry_after
    from storage.sqlite_firestore import is_sqlite_backend_enabled

    repo = get_ei_v3_repository()
    with _translate_v3_persistence_errors(allow_cached_reads=True):
        sync_state = repo.get_catalog_sync_state()
        retry_after = 0 if is_sqlite_backend_enabled() else get_firestore_quota_retry_after()
        index_stats = repo.get_catalog_index_stats(sync_state=sync_state, cached_only=retry_after > 0)
    payload: Dict[str, Any] = {
        "status": sync_state.model_dump(mode="json"),
        "indexStats": index_stats.model_dump(mode="json"),
    }
    retry_after = 0 if is_sqlite_backend_enabled() else get_firestore_quota_retry_after()
    if retry_after > 0:
        payload["degraded"] = True
        payload["quotaThrottled"] = True
        payload["retryAfterSeconds"] = retry_after
    return payload


@router.post("/admin/catalog/migrate")
def post_admin_catalog_migrate_v3(
    maxShards: int = 8,
    startAfterShard: Optional[str] = None,
    rebuildServingPool: bool = False,
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
) -> Dict[str, Any]:
    """Idempotently migrates legacy inline catalog shards to scalable per-title Firestore documents."""
    with _translate_v3_persistence_errors():
        return get_ei_v3_repository().migrate_legacy_catalog_shards(
            max_shards=max(1, min(8, maxShards)),
            start_after_shard=startAfterShard,
            rebuild_serving_pool=rebuildServingPool,
        )
