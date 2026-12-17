"""Cloud Recommendation & Homepage Composition Engine (EI 3.0).

Uses:
- Sharded cloud catalog retrieval (`ei.v3_catalog`) instead of client-supplied 120-item lists
- `UserUnderstandingProfileV3` + recent feedback outcomes
- `homepage_composition` Gemini route (`gemini-3.5-flash-lite`) for contextual rail composition & selection
- `decision_validation` (`gemini-decision-1`) to verify fit & constraint compliance
- Persisted Firestore snapshots (`meta/snapshot`) with stale-while-revalidate & distributed single-flight leases
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from typing import Any, Dict, List, Optional, Set

from pydantic import BaseModel, ConfigDict, Field

from ei.v3_catalog import retrieve_candidates_for_user
from ei.v3_models import (
    CatalogRecordV3,
    ComposeRequestV3,
    ComposeResponseV3,
    HomepageCompositionV3,
    HomepageRailItemV3,
    HomepageRailV3,
)
from ei.v3_repository import get_ei_v3_repository
from ei.v3_understanding import synthesize_user_understanding_v3
from gateway import (
    DecisionQuestionNoul,
    DecisionQuestionScore,
    GatewayError,
    GatewayRequestOptions,
    TaskPriority,
    get_model_gateway,
)

logger = logging.getLogger("laterbox_ei.v3_composer")

_ALLOWED_STRATEGIES = {
    "picked_for_you",
    "because_you_enjoyed",
    "discover_something_new",
    "similar_themes",
    "hidden_gems",
    "trending_in_interests",
    "explore_different_genre",
    "new_episodes",
    "franchise_discovery",
    "session_recommendations",
}


class _GeminiRailPlan(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=120)
    strategy: str = Field(default="picked_for_you", max_length=64)
    reasoning: str = Field(default="", max_length=260)
    anchorMediaKey: Optional[str] = Field(default=None, max_length=160)
    mediaKeys: List[str] = Field(default_factory=list, max_length=24)


class _GeminiHomepagePlan(BaseModel):
    model_config = ConfigDict(extra="ignore")

    rails: List[_GeminiRailPlan] = Field(default_factory=list, max_length=8)
    surpriseMediaKey: Optional[str] = Field(default=None, max_length=160)
    surpriseReason: str = Field(default="", max_length=220)


def _matched_dimensions_for_record(
    rec: CatalogRecordV3,
    profile: Optional[Any],
) -> List[str]:
    if profile is None:
        return []
    dims: List[str] = []
    pos_keys = {
        *(k.lower() for k, v in (getattr(profile, "longTermInterests", None) or {}).items() if v > 0.2),
        *(k.lower() for k, v in (getattr(profile, "recentInterests", None) or {}).items() if v > 0.2),
        *(k.lower() for k, v in (getattr(profile, "explicitPreferences", None) or {}).items() if v > 0.2),
    }
    for g in rec.genres:
        if g.lower() in pos_keys:
            dims.append(f"genre:{g}")
    for t in rec.themes:
        if t.lower().replace(" ", "_") in pos_keys or t.lower() in pos_keys:
            dims.append(f"theme:{t}")
    orig_prefs = getattr(profile, "originalLanguagePreferences", None) or {}
    if rec.originalLanguageCode and rec.originalLanguageCode.lower() in orig_prefs:
        entry = orig_prefs[rec.originalLanguageCode.lower()]
        if getattr(entry, "weight", 0.0) > 0.2:
            dims.append(f"original_language:{rec.originalLanguageName or rec.originalLanguageCode}")
    ind_prefs = getattr(profile, "cinemaIndustryPreferences", None) or {}
    for cl in rec.cinemaIndustryClusters:
        entry = ind_prefs.get(cl.upper())
        if entry is not None and getattr(entry, "weight", 0.0) > 0.2:
            dims.append(f"industry:{cl}")
    creator_prefs = getattr(profile, "creatorAffinities", None) or {}
    for cr in (*rec.directors[:2], *rec.creators[:2]):
        ck = cr.lower().replace(" ", "_")
        if ck in creator_prefs and creator_prefs[ck] > 0.2:
            dims.append(f"creator:{cr}")
    return list(dict.fromkeys(dims))[:10]


_INDUSTRY_DISPLAY_LABELS: Dict[str, str] = {
    "K_DRAMA": "K-Drama",
    "C_DRAMA": "C-Drama",
    "J_DRAMA": "J-Drama",
    "J_ANIME": "Anime",
    "ANIME": "Anime",
    "NOLLYWOOD": "Nollywood",
    "BOLLYWOOD": "Bollywood",
    "HOLLYWOOD": "Hollywood",
    "LATIN_AMERICAN": "Latin American",
    "BRITISH": "British",
    "FRENCH": "French",
    "SPANISH": "Spanish",
}


_ISO_LANGUAGE_LABELS: Dict[str, str] = {
    "en": "English",
    "ko": "Korean",
    "ja": "Japanese",
    "es": "Spanish",
    "fr": "French",
    "hi": "Hindi",
    "zh": "Chinese",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "tr": "Turkish",
    "th": "Thai",
    "ar": "Arabic",
    "yo": "Yoruba",
    "ig": "Igbo",
    "ha": "Hausa",
}


def _humanize_dimension_label(dim: str) -> str:
    raw = (dim or "").strip()
    if not raw:
        return ""
    if ":" in raw:
        prefix, value = raw.split(":", 1)
        prefix = prefix.strip().lower()
        value = value.strip()
        if not value:
            return ""
        if prefix == "industry":
            mapped = _INDUSTRY_DISPLAY_LABELS.get(value.upper())
            if mapped:
                return mapped
            return value.replace("_", " ").title()
        if prefix == "original_language":
            mapped_lang = _ISO_LANGUAGE_LABELS.get(value.lower())
            if mapped_lang:
                return mapped_lang
            if len(value) <= 3 and value.isalpha():
                return ""
            return value.replace("_", " ").title()
        if prefix in ("genre", "theme"):
            if "_" in value or value.islower():
                return value.replace("_", " ").title()
            return value
        if prefix == "creator":
            return value.replace("_", " ")
        return value.replace("_", " ")
    return raw.replace("_", " ")


def _to_rail_item(
    rec: CatalogRecordV3,
    *,
    recommendation_id: str,
    confidence: float = 0.72,
    reason: str = "",
    matched_dimensions: Optional[List[str]] = None,
) -> HomepageRailItemV3:
    primary_pres = rec.providers.get(rec.providerId) or (next(iter(rec.providers.values()), None) if rec.providers else None)
    best_stream_status = "UNKNOWN"
    if any(p.streamStatus == "PLAYABLE" for p in rec.providers.values()):
        best_stream_status = "PLAYABLE"
    elif rec.providers and all(p.streamStatus == "UNAVAILABLE" for p in rec.providers.values()):
        best_stream_status = "UNAVAILABLE"

    return HomepageRailItemV3(
        mediaKey=rec.mediaKey,
        canonicalId=rec.canonicalId or rec.mediaKey,
        titleId=rec.titleId or (primary_pres.providerItemId if primary_pres else ""),
        providerId=rec.providerId or (primary_pres.providerId if primary_pres else "moviebox"),
        providerItemId=(primary_pres.providerItemId if primary_pres else rec.titleId),
        detailPath=(primary_pres.detailPath if primary_pres else ""),
        kind=rec.format,
        title=rec.title,
        posterUrl=rec.posterUrl,
        backdropUrl=rec.backdropUrl,
        posterWidth=rec.posterWidth,
        posterHeight=rec.posterHeight,
        backdropWidth=rec.backdropWidth,
        backdropHeight=rec.backdropHeight,
        releaseDate=rec.releaseDate,
        releaseYear=rec.releaseYear,
        runtimeMinutes=rec.runtimeMinutes,
        overview=rec.synopsis[:600],
        genres=rec.genres[:6],
        originalLanguageCode=rec.originalLanguageCode,
        originalLanguageName=rec.originalLanguageName,
        productionCountries=rec.productionCountries[:8],
        cinemaIndustryClusters=rec.cinemaIndustryClusters[:6],
        imdbRating=rec.imdbRating,
        confidence=round(max(0.0, min(1.0, confidence)), 3),
        recommendationId=recommendation_id,
        reason=reason[:240],
        matchedThemes=rec.themes[:5],
        matchedDimensions=list(matched_dimensions or [])[:12],
        available=rec.available,
        streamStatus=best_stream_status,  # type: ignore[arg-type]
        providers={k: v.model_copy(deep=True) for k, v in rec.providers.items()},
    )


def _norm_title_key(title: Optional[str]) -> str:
    return " ".join((title or "").strip().lower().split())


def _build_non_personalized_composition(
    scope_key: str,
    records: List[CatalogRecordV3],
    *,
    excluded_keys: Set[str],
    consent_active: bool,
    status: str = "NON_PERSONALIZED",
    profile_version: int = 0,
    now_ms: Optional[int] = None,
) -> HomepageCompositionV3:
    cur_ms = now_ms or int(time.time() * 1000)
    eligible = [
        r for r in records
        if r.mediaKey not in excluded_keys and r.canonicalId not in excluded_keys
    ]
    by_popular = sorted(eligible, key=lambda r: (r.popularityScore, r.imdbRating or 0.0), reverse=True)
    by_recent = sorted(eligible, key=lambda r: (r.releaseDate, r.updatedAtMs), reverse=True)
    by_top = sorted(eligible, key=lambda r: (r.imdbRating or 0.0, r.popularityScore), reverse=True)

    used_keys: Set[str] = set()
    used_canonicals: Set[str] = set()
    used_titles: Set[str] = set()

    def _take_unique(pool: List[CatalogRecordV3], limit: int) -> List[CatalogRecordV3]:
        picked: List[CatalogRecordV3] = []
        for rec in pool:
            if len(picked) >= limit:
                break
            nt = _norm_title_key(rec.title)
            if (
                rec.mediaKey in used_keys
                or (rec.canonicalId and rec.canonicalId in used_canonicals)
                or (nt and nt in used_titles)
            ):
                continue
            picked.append(rec)
            used_keys.add(rec.mediaKey)
            if rec.canonicalId:
                used_canonicals.add(rec.canonicalId)
            if nt:
                used_titles.add(nt)
        return picked

    rails: List[HomepageRailV3] = []
    pop_items = _take_unique(by_popular, 10)
    if pop_items:
        rid = f"rec_np_pop_{uuid.uuid4().hex[:8]}"
        rails.append(
            HomepageRailV3(
                id="popular_catalogue",
                title="Popular on Laterbox",
                strategy="catalogue_popular",
                reasoning="Popular across Laterbox right now",
                priority=10,
                maxItems=10,
                recommendationId=rid,
                items=[_to_rail_item(r, recommendation_id=rid, confidence=0.55) for r in pop_items],
            )
        )
    recent_items = _take_unique(by_recent, 10)
    if recent_items:
        rid = f"rec_np_new_{uuid.uuid4().hex[:8]}"
        rails.append(
            HomepageRailV3(
                id="recently_added",
                title="Recently Added",
                strategy="catalogue_recent",
                reasoning="Freshly added to the catalogue",
                priority=20,
                maxItems=10,
                recommendationId=rid,
                items=[_to_rail_item(r, recommendation_id=rid, confidence=0.55) for r in recent_items],
            )
        )
    top_items = _take_unique(by_top, 10)
    if top_items:
        rid = f"rec_np_top_{uuid.uuid4().hex[:8]}"
        rails.append(
            HomepageRailV3(
                id="top_rated",
                title="Top Rated",
                strategy="catalogue_top_rated",
                reasoning="Highest-rated movies & series",
                priority=30,
                maxItems=10,
                recommendationId=rid,
                items=[_to_rail_item(r, recommendation_id=rid, confidence=0.55) for r in top_items],
            )
        )
    surprise_pick = _take_unique(by_popular, 1)

    return HomepageCompositionV3(
        snapshotId=f"snap_{uuid.uuid4().hex[:12]}",
        scopeKey=scope_key,
        generatedAtMs=cur_ms,
        expiresAtMs=cur_ms + 900_000,
        staleUntilMs=cur_ms + 86_400_000,
        profileVersion=profile_version,
        sessionContextVersion="non_personalized",
        consentActive=consent_active,
        personalized=False,
        refreshStatus=status,  # type: ignore[arg-type]
        usedCloudModel=False,
        usedDecision1=False,
        catalogSource="cloud_catalog",
        rails=rails,
        surpriseMe=_to_rail_item(surprise_pick[0], recommendation_id="rec_np_surprise", confidence=0.5) if surprise_pick else None,
    )


def _hash_list(values: List[str]) -> str:
    return hashlib.sha256("|".join(values).encode("utf-8")).hexdigest()[:12]


_NON_PERS_CACHE: Dict[Tuple[str, bool, str], Tuple[HomepageCompositionV3, float]] = {}
_NON_PERS_CACHE_TTL_SEC = 120.0


def _get_or_build_non_personalized_cached(
    *,
    repo: Any,
    scope_key: str,
    excluded_keys: Set[str],
    consent_active: bool,
    status: str,
    now_ms: int,
) -> HomepageCompositionV3:
    now_mono = time.monotonic()
    cache_key = ("global", consent_active, status)
    if not excluded_keys:
        cached = _NON_PERS_CACHE.get(cache_key)
        if cached is not None and now_mono < cached[1]:
            return cached[0].model_copy(update={"scopeKey": scope_key})

    all_catalog = (
        repo.get_catalog_serving_pool()
        if hasattr(repo, "get_catalog_serving_pool")
        else repo.list_all_catalog_records()
    )
    comp = _build_non_personalized_composition(
        scope_key,
        all_catalog,
        excluded_keys=excluded_keys,
        consent_active=consent_active,
        status=status,
        now_ms=now_ms,
    )
    if not excluded_keys:
        if len(_NON_PERS_CACHE) >= 8:
            _NON_PERS_CACHE.clear()
        _NON_PERS_CACHE[cache_key] = (comp, now_mono + _NON_PERS_CACHE_TTL_SEC)
    return comp


async def compose_homepage_v3(
    scope_key: str,
    req: ComposeRequestV3,
) -> ComposeResponseV3:
    """Orchestrates EI 3.0 cloud homepage composition with stale-while-revalidate caching & single-flight leases."""
    repo = get_ei_v3_repository()
    gw = get_model_gateway()
    policy = gw.get_policy()
    now_ms = int(time.time() * 1000)

    consent = repo.get_consent(scope_key)
    excluded_keys: Set[str] = set(req.hiddenKeys) | set(req.mutedKeys)
    completed_keys: Set[str] = set(req.completedKeys or ())

    # Hard consent gate: opted-out users NEVER trigger Gemini personalization or receive personalized snapshots
    if not consent.cloudPersonalizationConsent or not policy.eiV3Enabled:
        non_pers = _get_or_build_non_personalized_cached(
            repo=repo,
            scope_key=scope_key,
            excluded_keys=excluded_keys,
            consent_active=consent.cloudPersonalizationConsent,
            status="NON_PERSONALIZED",
            now_ms=now_ms,
        )
        return ComposeResponseV3(composition=non_pers, servedFromCache=True, refreshTriggered=False)

    existing_profile = repo.get_profile(scope_key)
    if existing_profile is not None:
        for nk, nv in existing_profile.negativePreferences.items():
            if nk.startswith("title:") and nv >= 0.8:
                excluded_keys.add(nk.removeprefix("title:"))

    # Check persisted snapshot fast-path BEFORE loading catalog shards/records
    cached_snapshot = repo.get_snapshot(scope_key)
    prof_ver = existing_profile.profileVersion if existing_profile else 0
    is_dirty = bool(existing_profile and existing_profile.dirty)

    if cached_snapshot is not None and not req.refresh:
        if now_ms < cached_snapshot.expiresAtMs and not is_dirty and cached_snapshot.profileVersion == prof_ver:
            return ComposeResponseV3(
                composition=cached_snapshot.model_copy(update={"refreshStatus": "FRESH"}),
                servedFromCache=True,
                refreshTriggered=False,
            )
        if now_ms < cached_snapshot.staleUntilMs:
            return ComposeResponseV3(
                composition=cached_snapshot.model_copy(update={"refreshStatus": "STALE"}),
                servedFromCache=True,
                refreshTriggered=bool(is_dirty or now_ms >= cached_snapshot.expiresAtMs),
            )

    # Refresh needed: acquire distributed Firestore single-flight lease
    lease_owner = f"worker_{uuid.uuid4().hex[:10]}"
    acquired, lease_reason = repo.try_acquire_refresh_lease(
        scope_key,
        owner_id=lease_owner,
        ttl_sec=float(policy.refreshLeaseTtlSec),
        max_per_hour=int(policy.maxComposeRefreshesPerUserPerHour),
    )
    if not acquired:
        if cached_snapshot is not None:
            return ComposeResponseV3(
                composition=cached_snapshot.model_copy(update={"refreshStatus": "STALE_REFRESHING"}),
                servedFromCache=True,
                refreshTriggered=False,
                leaseActive=(lease_reason == "lease_held"),
            )
        all_catalog = repo.get_catalog_serving_pool()
        fallback_np = _build_non_personalized_composition(
            scope_key,
            all_catalog,
            excluded_keys=excluded_keys,
            consent_active=True,
            status="PENDING",
            profile_version=prof_ver,
            now_ms=now_ms,
        )
        return ComposeResponseV3(
            composition=fallback_np,
            servedFromCache=False,
            refreshTriggered=False,
            leaseActive=(lease_reason == "lease_held"),
        )

    try:
        # Step 1-2: Ensure User Understanding is up to date if dirty
        if existing_profile is None or existing_profile.dirty:
            profile, _ = await synthesize_user_understanding_v3(scope_key, force_cloud=False, mode="incremental")
        else:
            profile = existing_profile

        # Step 3-4: Retrieve relevant + exploration catalog candidates from sharded index
        candidates, used_embeddings = await retrieve_candidates_for_user(
            profile,
            excluded_keys=excluded_keys,
            completed_keys=completed_keys,
            query_hints=req.recentSearchHints,
            limit=72,
            use_semantic_embeddings=policy.semanticRetrievalEnabled,
        )
        if (
            candidates
            and policy.streamVerificationEnabled
            and policy.streamVerificationMaxChecksPerCompose > 0
        ):
            try:
                from ei.v3_catalog import is_record_eligible_for_recommendation
                from ei.v3_ingestion import spot_verify_catalog_streams

                sv_res = await spot_verify_catalog_streams(
                    candidates[: max(6, policy.streamVerificationMaxChecksPerCompose * 2)],
                    max_checks=policy.streamVerificationMaxChecksPerCompose,
                )
                if sv_res.get("checked", 0) > 0:
                    refreshed: List[CatalogRecordV3] = []
                    for c in candidates:
                        latest = repo.resolve_catalog_record(c.canonicalId) or c
                        ok_elig, _ = is_record_eligible_for_recommendation(
                            latest,
                            allow_unknown_stream_status=policy.allowUnknownStreamStatusInRecommendations,
                        )
                        if ok_elig:
                            refreshed.append(latest)
                    candidates = refreshed
            except Exception:
                pass
        if not candidates:
            if cached_snapshot is not None:
                return ComposeResponseV3(
                    composition=cached_snapshot.model_copy(update={"refreshStatus": "STALE"}),
                    servedFromCache=True,
                    refreshTriggered=False,
                )
            empty_comp = _build_non_personalized_composition(
                scope_key,
                [],
                excluded_keys=excluded_keys,
                consent_active=True,
                status="DEGRADED",
                profile_version=profile.profileVersion,
                now_ms=now_ms,
            )
            return ComposeResponseV3(composition=empty_comp, servedFromCache=False, refreshTriggered=False)

        candidates_by_key: Dict[str, CatalogRecordV3] = {}
        for c in candidates:
            candidates_by_key[c.mediaKey] = c
            candidates_by_key.setdefault(c.canonicalId, c)
            for pval in c.providers.values():
                if pval.mediaKey:
                    candidates_by_key.setdefault(pval.mediaKey, c)
        recent_events = repo.list_recent_events(scope_key, limit=25)
        eval_metrics = repo.get_evaluation_metrics(scope_key)

        used_cloud = False
        used_d1 = False
        model_used = ""
        fallback_used = False
        gemini_plan: Optional[_GeminiHomepagePlan] = None
        d1_fit_scores: Dict[str, float] = {}
        d1_rejected: Set[str] = set()

        if not policy.globalPaused:
            orig_lang_summary = {
                k: round(v.weight, 2)
                for k, v in sorted(profile.originalLanguagePreferences.items(), key=lambda kv: -kv[1].weight)[:8]
            }
            country_summary = {
                k: round(v.weight, 2)
                for k, v in sorted(profile.productionCountryPreferences.items(), key=lambda kv: -kv[1].weight)[:8]
            }
            industry_summary = {
                k: round(v.weight, 2)
                for k, v in sorted(profile.cinemaIndustryPreferences.items(), key=lambda kv: -kv[1].weight)[:8]
            }
            compact_profile = {
                "summary": profile.summaryNarrative[:360],
                "explorationAppetite": profile.explorationAppetite,
                "longTerm": dict(sorted(profile.longTermInterests.items(), key=lambda kv: -kv[1])[:10]),
                "recent": dict(sorted(profile.recentInterests.items(), key=lambda kv: -kv[1])[:10]),
                "explicit": dict(sorted(profile.explicitPreferences.items(), key=lambda kv: -kv[1])[:10]),
                "negative": dict(sorted(profile.negativePreferences.items(), key=lambda kv: -kv[1])[:8]),
                "mood": dict(list(profile.moodPreferences.items())[:6]),
                "pacing": dict(list(profile.pacingPreferences.items())[:5]),
                "originalLanguages": orig_lang_summary,
                "productionCountries": country_summary,
                "cinemaIndustries": industry_summary,
                "audioTrackPreferences": dict(list(profile.audioTrackPreferences.items())[:6]),
                "session": {
                    "label": profile.sessionIntent.intentLabel,
                    "classification": profile.sessionIntent.classification,
                    "queries": profile.sessionIntent.recentQueries[-5:],
                },
                "feedback": {
                    "openRate": eval_metrics.openRate,
                    "dismissalRate": eval_metrics.dismissalRate,
                },
            }
            compact_catalog = [
                {
                    "mediaKey": c.mediaKey,
                    "title": c.title[:80],
                    "format": c.format,
                    "year": c.releaseYear,
                    "genres": c.genres[:4],
                    "themes": c.themes[:4],
                    "originalLanguage": c.originalLanguageCode,
                    "productionCountries": c.productionCountries[:3],
                    "cinemaIndustries": c.cinemaIndustryClusters[:3],
                    "franchise": c.franchiseStem,
                    "rating": c.imdbRating,
                    "watchedBefore": c.mediaKey in completed_keys or c.canonicalId in completed_keys,
                    "synopsis": c.synopsis[:160],
                }
                for c in candidates
            ]
            prompt_payload = json.dumps(
                {
                    "SURFACE": req.surfaceKey,
                    "USER_UNDERSTANDING": compact_profile,
                    "RECENT_WATCH_HISTORY_KEYS": req.watchHistoryKeys[:20],
                    "RECENT_EVENTS": [
                        {
                            "type": e.signalType,
                            "q": e.searchQuery,
                            "key": e.targetKey,
                            **(
                                {"season": e.seasonNumber, "episode": e.episodeNumber}
                                if e.seasonNumber is not None and e.episodeNumber is not None
                                else {}
                            ),
                            **(
                                {
                                    "watchProgressPct": round(
                                        max(0.0, min(100.0, (e.positionMs / float(e.durationMs)) * 100.0)),
                                        1,
                                    )
                                }
                                if e.positionMs is not None and e.durationMs is not None and e.durationMs > 0
                                else {}
                            ),
                        }
                        for e in recent_events[-12:]
                    ],
                    "AVAILABLE_CATALOG": compact_catalog,
                },
                ensure_ascii=False,
            )
            system_inst = (
                "You are Laterbox's Cloud Homepage Composer. Design a personalized discovery layout using ONLY the provided "
                "AVAILABLE_CATALOG mediaKeys. Choose 3 to 6 relevant rails from strategies: picked_for_you, because_you_enjoyed, "
                "discover_something_new, similar_themes, hidden_gems, trending_in_interests, explore_different_genre, "
                "franchise_discovery, session_recommendations. Target 8 to 10 unique mediaKeys per rail (never invent keys or pad with "
                "irrelevant entries). Respect verified originalLanguage, productionCountries, and "
                "cinemaIndustries (do not treat English-dubbed anime/K-drama as English-original cinema). Avoid repeating identical "
                "titles across adjacent rails, avoid items in RECENT_WATCH_HISTORY_KEYS unless strong rewatch fit, avoid heavy single-genre or single-region monotony unless session intent clearly focuses on it, "
                "avoid items in negative/completed lists unless strong rewatch fit, ground every reasoning sentence strictly in actual plot, "
                "theme, genre, or verified regional attributes (never fabricate watch history or unsupported facts), and pick one unexpected "
                "surpriseMediaKey. Return valid JSON matching _GeminiHomepagePlan."
            )
            try:
                comp_cache_key = gw.make_cache_key(
                    "compose_v3",
                    {
                        "scope": scope_key,
                        "surface": req.surfaceKey,
                        "pver": profile.profileVersion,
                        "sess": profile.sessionIntent.classification,
                        "histHash": _hash_list(req.watchHistoryKeys[:50]),
                        "exclHash": _hash_list(sorted(excluded_keys)[:50]),
                        "compHash": _hash_list(sorted(completed_keys)[:50]),
                        "searchHash": _hash_list(req.recentSearchHints[:8]),
                        "regHash": _hash_list(
                            sorted([*orig_lang_summary.keys(), *industry_summary.keys()])
                        ),
                        "refresh": req.refresh,
                        "cands": [c.mediaKey for c in candidates[:20]],
                    },
                )
                gen_res = await gw.generate_structured(
                    options=GatewayRequestOptions(
                        task="homepage_composition",
                        priority=TaskPriority.USER_FACING,
                        cacheKey=comp_cache_key,
                        cacheTtlSec=min(300.0, float(policy.homepageCompositionTtlSec)),
                    ),
                    system_instruction=system_inst,
                    contents=[{"role": "user", "parts": [{"text": prompt_payload}]}],
                    response_schema_model=_GeminiHomepagePlan,
                    temperature=0.25,
                    max_output_tokens=2400,
                )
                if isinstance(gen_res.parsedJson, dict):
                    gemini_plan = _GeminiHomepagePlan.model_validate(gen_res.parsedJson)
                    used_cloud = True
                    model_used = gen_res.model
                    fallback_used = gen_res.fallbackUsed
            except GatewayError as exc:
                logger.debug("Gemini homepage composition failed (%s): %s", scope_key, exc.kind.value)
            except Exception as exc:
                logger.debug("Gemini homepage composition parse error (%s): %s", scope_key, type(exc).__name__)

        # Step 7-8: Validate Gemini output against catalog IDs, exclusions, and optional Decision 1 check
        validated_rails: List[HomepageRailV3] = []
        used_item_keys: Set[str] = set()
        used_canonicals_early: Set[str] = set()
        used_titles_early: Set[str] = set()
        top_keys_for_validation: List[str] = []

        if gemini_plan is not None and gemini_plan.rails:
            for rplan in gemini_plan.rails:
                valid_items: List[HomepageRailItemV3] = []
                rec_id = f"rec_{_sanitize_id(rplan.id)}_{uuid.uuid4().hex[:8]}"
                rail_keys_added: Set[str] = set()
                rail_canonicals_added: Set[str] = set()
                rail_titles_added: Set[str] = set()
                rail_top_candidates: List[str] = []
                for mk in rplan.mediaKeys:
                    cand = candidates_by_key.get(mk)
                    if cand is None or mk in excluded_keys or mk in used_item_keys or mk in rail_keys_added:
                        continue
                    nt = _norm_title_key(cand.title)
                    if (
                        cand.mediaKey in used_item_keys
                        or cand.mediaKey in rail_keys_added
                        or (cand.canonicalId and (cand.canonicalId in used_canonicals_early or cand.canonicalId in rail_canonicals_added))
                        or (nt and (nt in used_titles_early or nt in rail_titles_added))
                    ):
                        continue
                    valid_items.append(
                        _to_rail_item(
                            cand,
                            recommendation_id=rec_id,
                            confidence=0.82,
                            reason=rplan.reasoning,
                            matched_dimensions=_matched_dimensions_for_record(cand, profile),
                        )
                    )
                    rail_keys_added.add(mk)
                    rail_keys_added.add(cand.mediaKey)
                    if cand.canonicalId:
                        rail_canonicals_added.add(cand.canonicalId)
                    if nt:
                        rail_titles_added.add(nt)
                    rail_top_candidates.append(mk)
                    if len(valid_items) >= 10:
                        break
                if valid_items:
                    strat = rplan.strategy if rplan.strategy in _ALLOWED_STRATEGIES else "picked_for_you"
                    is_byw_rail = (
                        strat == "because_you_enjoyed"
                        or rplan.strategy == "because_you_watched"
                        or (rplan.title or "").strip().lower().startswith("because you watched")
                    )
                    resolved_anchor_key: Optional[str] = None
                    if is_byw_rail:
                        eligible_completed: Set[str] = set()
                        for ck in completed_keys:
                            if ck in excluded_keys:
                                continue
                            eligible_completed.add(ck)
                            crec = repo.resolve_catalog_record(ck)
                            if crec is not None:
                                eligible_completed.add(crec.mediaKey)
                                if crec.canonicalId:
                                    eligible_completed.add(crec.canonicalId)
                        raw_anchor = (rplan.anchorMediaKey or "").strip()
                        if raw_anchor:
                            arec = repo.resolve_catalog_record(raw_anchor)
                            anchor_matches = (
                                raw_anchor in eligible_completed
                                or (arec is not None and (arec.mediaKey in eligible_completed or (arec.canonicalId and arec.canonicalId in eligible_completed)))
                            )
                            if not anchor_matches:
                                continue
                            resolved_anchor_key = raw_anchor
                        elif req.completedKeys is not None and not eligible_completed:
                            continue
                    else:
                        resolved_anchor_key = rplan.anchorMediaKey if rplan.anchorMediaKey in candidates_by_key else None
                    used_item_keys.update(rail_keys_added)
                    used_canonicals_early.update(rail_canonicals_added)
                    used_titles_early.update(rail_titles_added)
                    for tmk in rail_top_candidates:
                        if len(top_keys_for_validation) < 8:
                            top_keys_for_validation.append(tmk)
                    validated_rails.append(
                        HomepageRailV3(
                            id=_sanitize_id(rplan.id) or f"rail_{len(validated_rails) + 1}",
                            title=rplan.title[:120],
                            strategy=strat,
                            priority=(len(validated_rails) + 1) * 10,
                            maxItems=10,
                            recommendationId=rec_id,
                            reasoning=rplan.reasoning[:280],
                            anchorMediaKey=resolved_anchor_key,
                            items=valid_items,
                        )
                    )

        # Decision 1 safety & fit validation on top selected titles when cloud composition ran
        if validated_rails and top_keys_for_validation and not policy.globalPaused:
            try:
                questions: Dict[str, Any] = {}
                for idx, mk in enumerate(top_keys_for_validation):
                    c = candidates_by_key[mk]
                    questions[f"fit_{idx}"] = DecisionQuestionScore(
                        instructions=f"Rate personal fit for '{c.title[:60]}' ({', '.join(c.genres[:3])}).",
                        criteria=["Poor", "Weak", "Moderate", "Strong", "Exceptional"],
                    )
                    questions[f"avoid_{idx}"] = DecisionQuestionNoul(
                        instructions=f"Does '{c.title[:60]}' conflict with user dislikes or negative preferences?",
                    )
                d1_input = json.dumps(
                    {
                        "summary": profile.summaryNarrative[:250],
                        "negative": list(profile.negativePreferences.keys())[:10],
                        "titles": [candidates_by_key[mk].title for mk in top_keys_for_validation],
                    },
                    ensure_ascii=False,
                )
                d1_cache_key = gw.make_cache_key(
                    "d1_v3",
                    {
                        "s": scope_key,
                        "pver": profile.profileVersion,
                        "negHash": _hash_list(sorted(profile.negativePreferences.keys())[:20]),
                        "k": top_keys_for_validation,
                    },
                )
                d1_res = await gw.decide(
                    options=GatewayRequestOptions(
                        task="decision_validation",
                        priority=TaskPriority.USER_FACING,
                        cacheKey=d1_cache_key,
                        cacheTtlSec=180.0,
                    ),
                    shared_input=d1_input,
                    questions=questions,
                )
                used_d1 = True
                for idx, mk in enumerate(top_keys_for_validation):
                    afit = d1_res.answers.get(f"fit_{idx}")
                    aavoid = d1_res.answers.get(f"avoid_{idx}")
                    if afit and afit.score is not None:
                        d1_fit_scores[mk] = round(float(afit.score) / 4.0, 3)
                    if aavoid and (aavoid.noul or 0.0) >= 0.72 and aavoid.confidence >= policy.decision1ClassificationConfidenceMin:
                        d1_rejected.add(mk)
            except GatewayError as exc:
                logger.debug("Decision 1 validation skipped (%s): %s", scope_key, exc.kind.value)
            except Exception:
                pass

        if d1_rejected or d1_fit_scores:
            cleaned_rails: List[HomepageRailV3] = []
            for rail in validated_rails:
                kept = []
                for it in rail.items:
                    if it.mediaKey in d1_rejected:
                        continue
                    if it.mediaKey in d1_fit_scores:
                        it.confidence = round((it.confidence + d1_fit_scores[it.mediaKey]) / 2.0, 3)
                    kept.append(it)
                if kept:
                    rail.items = kept
                    cleaned_rails.append(rail)
            validated_rails = cleaned_rails

        # Enforce consistent 8-10 items per personalized rail without duplicating across rails or fabricating items
        watch_avoid: Set[str] = set(req.watchHistoryKeys) | completed_keys
        used_item_keys = {it.mediaKey for rail in validated_rails for it in rail.items}
        used_canonicals: Set[str] = set()
        used_titles: Set[str] = set()
        for rail in validated_rails:
            for it in rail.items:
                nt = _norm_title_key(it.title)
                if nt:
                    used_titles.add(nt)
                cand_rec = candidates_by_key.get(it.mediaKey)
                if cand_rec is not None and cand_rec.canonicalId:
                    used_canonicals.add(cand_rec.canonicalId)

        if validated_rails:
            from ei.v3_catalog import is_record_eligible_for_recommendation

            fallback_catalog: Optional[List[CatalogRecordV3]] = None
            strict_unwatched_strategies = {
                "picked_for_you",
                "discover_something_new",
                "explore_different_genre",
            }
            for rail in validated_rails:
                rail.maxItems = 10
                if len(rail.items) > 10:
                    removed = rail.items[10:]
                    rail.items = rail.items[:10]
                    for r_it in removed:
                        used_item_keys.discard(r_it.mediaKey)
                        r_nt = _norm_title_key(r_it.title)
                        if r_nt:
                            used_titles.discard(r_nt)
                        r_cand = candidates_by_key.get(r_it.mediaKey)
                        if r_cand is not None:
                            used_canonicals.discard(r_cand.canonicalId)
                if len(rail.items) >= 8:
                    continue

                rail_seen_keys: Set[str] = {it.mediaKey for it in rail.items}
                rail_rec_id = rail.recommendationId or f"rec_{_sanitize_id(rail.id)}_{uuid.uuid4().hex[:8]}"

                def _try_append_pool(pool: List[CatalogRecordV3], allow_watched: bool) -> None:
                    for cand in pool:
                        if len(rail.items) >= 8:
                            break
                        mk = cand.mediaKey
                        nt = _norm_title_key(cand.title)
                        if (
                            not mk
                            or mk in excluded_keys
                            or mk in d1_rejected
                            or mk in rail_seen_keys
                            or mk in used_item_keys
                            or (cand.canonicalId and cand.canonicalId in used_canonicals)
                            or (nt and nt in used_titles)
                        ):
                            continue
                        if not allow_watched and (mk in watch_avoid or (cand.canonicalId and cand.canonicalId in watch_avoid)):
                            continue
                        conf = 0.72
                        if mk in d1_fit_scores:
                            conf = round((conf + d1_fit_scores[mk]) / 2.0, 3)
                        rail.items.append(
                            _to_rail_item(
                                cand,
                                recommendation_id=rail_rec_id,
                                confidence=conf,
                                reason=rail.reasoning or "Matched to your discovery profile.",
                                matched_dimensions=_matched_dimensions_for_record(cand, profile),
                            )
                        )
                        rail_seen_keys.add(mk)
                        used_item_keys.add(mk)
                        if cand.canonicalId:
                            used_canonicals.add(cand.canonicalId)
                        if nt:
                            used_titles.add(nt)

                _try_append_pool(candidates, allow_watched=False)
                if len(rail.items) < 8 and rail.strategy not in strict_unwatched_strategies:
                    _try_append_pool(candidates, allow_watched=True)
                if len(rail.items) < 8:
                    if fallback_catalog is None:
                        eligible_extra: List[CatalogRecordV3] = []
                        for rec in repo.get_catalog_serving_pool(include_unavailable=False):
                            ok_elig, _ = is_record_eligible_for_recommendation(
                                rec,
                                allow_unknown_stream_status=policy.allowUnknownStreamStatusInRecommendations,
                            )
                            if ok_elig:
                                eligible_extra.append(rec)
                        eligible_extra.sort(key=lambda r: -(r.popularityScore or 0.0))
                        fallback_catalog = eligible_extra
                    _try_append_pool(fallback_catalog, allow_watched=False)
                    if len(rail.items) < 8 and rail.strategy not in strict_unwatched_strategies:
                        _try_append_pool(fallback_catalog, allow_watched=True)

        # If Gemini failed or returned zero valid rails: preserve last valid snapshot before falling back
        if not validated_rails:
            if cached_snapshot is not None:
                degraded = cached_snapshot.model_copy(
                    update={"refreshStatus": "DEGRADED", "usedCloudModel": False}
                )
                return ComposeResponseV3(composition=degraded, servedFromCache=True, refreshTriggered=False)
            np_comp = _build_non_personalized_composition(
                scope_key,
                candidates,
                excluded_keys=excluded_keys,
                consent_active=True,
                status="DEGRADED",
                profile_version=profile.profileVersion,
                now_ms=now_ms,
            )
            return ComposeResponseV3(composition=np_comp, servedFromCache=False, refreshTriggered=False)

        surprise_item: Optional[HomepageRailItemV3] = None
        if gemini_plan and gemini_plan.surpriseMediaKey and gemini_plan.surpriseMediaKey in candidates_by_key:
            s_cand = candidates_by_key[gemini_plan.surpriseMediaKey]
            s_nt = _norm_title_key(s_cand.title)
            if (
                s_cand.mediaKey not in excluded_keys
                and s_cand.mediaKey not in d1_rejected
                and s_cand.mediaKey not in used_item_keys
                and (not s_cand.canonicalId or s_cand.canonicalId not in used_canonicals)
                and (not s_nt or s_nt not in used_titles)
            ):
                surprise_item = _to_rail_item(
                    s_cand,
                    recommendation_id=f"rec_surprise_{uuid.uuid4().hex[:8]}",
                    confidence=0.78,
                    reason=gemini_plan.surpriseReason or "Picked as an exploratory discovery beyond your usual queue.",
                )
                used_item_keys.add(s_cand.mediaKey)
                if s_cand.canonicalId:
                    used_canonicals.add(s_cand.canonicalId)
                if s_nt:
                    used_titles.add(s_nt)

        # Select 1-2 additive landscape EI hero picks distinct from visible rails and watch history
        ei_hero_picks: List[HomepageRailItemV3] = []
        seen_hero_titles: Set[str] = set()
        for cand in candidates:
            if len(ei_hero_picks) >= 2:
                break
            mk = cand.mediaKey
            norm_title = _norm_title_key(cand.title)
            if (
                not mk
                or mk in excluded_keys
                or mk in d1_rejected
                or mk in used_item_keys
                or mk in watch_avoid
                or (cand.canonicalId and cand.canonicalId in used_canonicals)
                or (cand.canonicalId and cand.canonicalId in watch_avoid)
                or (norm_title and (norm_title in seen_hero_titles or norm_title in used_titles))
            ):
                continue
            if not cand.backdropUrl or not cand.backdropWidth or not cand.backdropHeight:
                continue
            if cand.backdropHeight <= 0 or (cand.backdropWidth / float(cand.backdropHeight)) < 1.4:
                continue
            dims = _matched_dimensions_for_record(cand, profile)
            conf = 0.82
            if mk in d1_fit_scores:
                conf = round((conf + d1_fit_scores[mk]) / 2.0, 3)
            if conf < 0.72:
                continue
            seen_dim_labels: Set[str] = set()
            human_dims: List[str] = []
            for d in dims:
                lbl = _humanize_dimension_label(d)
                if lbl and lbl.lower() not in seen_dim_labels:
                    seen_dim_labels.add(lbl.lower())
                    human_dims.append(lbl)
            hero_reason = (
                f"For you — matches your {', '.join(human_dims[:2])} taste."
                if human_dims
                else "Picked for you based on your viewing taste."
            )
            ei_hero_picks.append(
                _to_rail_item(
                    cand,
                    recommendation_id=f"rec_hero_{uuid.uuid4().hex[:8]}",
                    confidence=conf,
                    reason=hero_reason,
                    matched_dimensions=dims,
                )
            )
            if norm_title:
                seen_hero_titles.add(norm_title)
                used_titles.add(norm_title)
            used_item_keys.add(mk)
            if cand.canonicalId:
                used_canonicals.add(cand.canonicalId)

        sess_sig = hashlib.sha256(
            f"{profile.sessionIntent.classification}:{','.join(profile.sessionIntent.recentQueries[-3:])}".encode("utf-8")
        ).hexdigest()[:12]
        composition = HomepageCompositionV3(
            snapshotId=f"snap_{uuid.uuid4().hex[:12]}",
            scopeKey=scope_key,
            generatedAtMs=now_ms,
            expiresAtMs=now_ms + int(policy.homepageCompositionTtlSec * 1000),
            staleUntilMs=now_ms + int(policy.homepageCompositionStaleMaxSec * 1000),
            profileVersion=profile.profileVersion,
            sessionContextVersion=sess_sig,
            consentActive=True,
            personalized=True,
            refreshStatus="FRESH",
            usedCloudModel=used_cloud,
            usedDecision1=used_d1,
            modelUsed=model_used,
            fallbackUsed=fallback_used,
            catalogSource="cloud_catalog+embeddings" if used_embeddings else "cloud_catalog",
            rails=validated_rails,
            eiHeroPicks=ei_hero_picks,
            surpriseMe=surprise_item,
        )
        saved = repo.save_snapshot(scope_key, composition)
        return ComposeResponseV3(composition=saved, servedFromCache=False, refreshTriggered=True)
    finally:
        repo.release_refresh_lease(scope_key, lease_owner)


def _sanitize_id(raw: str) -> str:
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in (raw or "").strip().lower()).strip("_")[:64]
