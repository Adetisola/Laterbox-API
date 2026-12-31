"""Hybrid Recommendation Intelligence 2.0 orchestrator combining semantic profiles, Decision 1 scoring, and MMR."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import threading
import time
import weakref
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from pydantic import BaseModel, ConfigDict, Field

from ei.media_understanding import analyze_media_deterministic, enrich_media_item
from ei.models import (
    BecauseYouWatchedGroupResponse,
    CloudUserProfile,
    MediaCatalogueItemInput,
    MediaContentProfileV2,
    RankedRecommendationItem,
    RecommendationRequestV2,
    RecommendationResponseV2,
    SurfaceScope,
    compute_metadata_version,
)
from ei.repository import get_ei_repository
from gateway import (
    DecisionQuestionChoice,
    DecisionQuestionNoul,
    DecisionQuestionScore,
    GatewayError,
    GatewayRequestOptions,
    TaskPriority,
    get_model_gateway,
)

logger = logging.getLogger("laterbox_ei.recommendations")

RANKING_VERSION = "ei-rec-2.0"


class _SemanticCandidateBonus(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mediaKey: str
    bonus: float = Field(default=0.0, ge=-2.0, le=3.0)
    reason: str = Field(default="", max_length=200)


class _GenerativeRerankResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    adjustments: List[_SemanticCandidateBonus] = Field(default_factory=list, max_length=20)


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / float(union) if union > 0 else 0.0


def _compute_profile_similarity(a: MediaContentProfileV2, b: MediaContentProfileV2) -> float:
    if {a.audienceClass, b.audienceClass} == {"KIDS_FAMILY", "MATURE"}:
        return 0.0
    same_franchise = bool(a.franchiseStem and a.franchiseStem == b.franchiseStem)
    a_anime = any((t or "").strip().lower() == "anime" for t in (a.genres + a.subgenres))
    b_anime = any((t or "").strip().lower() == "anime" for t in (b.genres + b.subgenres))
    if not same_franchise and a_anime != b_anime and (a.visualStyle == "LIVE_ACTION" or b.visualStyle == "LIVE_ACTION"):
        return 0.0
    score = (
        0.26 * _jaccard(set(a.narrativeThemes), set(b.narrativeThemes))
        + 0.20 * _jaccard(set(a.subgenres), set(b.subgenres))
        + 0.16 * _jaccard(set(a.emotionalTone), set(b.emotionalTone))
        + 0.14 * _jaccard(set(a.genres), set(b.genres))
        + 0.10 * _jaccard(set(a.characterDynamics), set(b.characterDynamics))
        + 0.08 * _jaccard(set(a.synopsisTokens), set(b.synopsisTokens))
        + 0.06 * _jaccard(set(a.storyStructure), set(b.storyStructure))
    )
    if same_franchise:
        score += 0.18
    if a.pacing != "UNKNOWN" and a.pacing == b.pacing:
        score += 0.05
    if not same_franchise and a.visualStyle != "UNKNOWN" and b.visualStyle != "UNKNOWN" and a.visualStyle != b.visualStyle:
        score *= 0.35
    return min(1.0, score * (0.4 + 0.6 * min(a.metadataQuality, b.metadataQuality)))


def _normalize_tag_slug(raw: str) -> str:
    cleaned = (raw or "").strip().lower()
    if not cleaned:
        return ""
    out_chars: List[str] = []
    prev_us = False
    for ch in cleaned:
        if ch.isalnum():
            out_chars.append(ch)
            prev_us = False
        else:
            if not prev_us:
                out_chars.append("_")
                prev_us = True
    return "".join(out_chars).strip("_")


def _score_deterministic_candidate(
    candidate: MediaCatalogueItemInput,
    cprof: MediaContentProfileV2,
    user_profile: Optional[CloudUserProfile],
    *,
    disliked_keys: Set[str],
    hidden_keys: Set[str],
    muted_keys: Set[str],
    session_exposure_counts: Dict[str, int],
    surface_scope: SurfaceScope = "MOVIES",
) -> Tuple[float, List[str], List[str]]:
    if cprof.mediaKey in disliked_keys or cprof.mediaKey in hidden_keys:
        return -50.0, ["excluded_by_explicit_feedback"], []

    score = 0.0
    matched: List[str] = []
    reasons: List[str] = []

    if user_profile is None:
        base = (0.4 if candidate.isPopular else 0.0) + ((candidate.imdbRating or 6.5) - 6.0) * 0.25
        if cprof.mediaKey in muted_keys:
            base -= 1.2
        exposures = int(session_exposure_counts.get(cprof.mediaKey, 0) or 0)
        if exposures > 0:
            base -= min(5, exposures) * 1.15
        return round(base, 4), ["popular_baseline"], []

    # 1. Explicit facet & genre alignment (strictly isolated by surfaceScope)
    facet_scores: Dict[str, float] = {}
    for f in user_profile.facets:
        if f.isSuppressedByUser:
            continue
        if f.facetType in ("EXPLICIT_LIKE", "EXPLICIT_DISLIKE") or f.facetKey.startswith("explicit:"):
            continue
        if f.surfaceScope not in (surface_scope, "ALL"):
            continue
        label_slug = _normalize_tag_slug(f.displayLabel)
        key_tail = _normalize_tag_slug(f.facetKey.split(":")[-1]) if ":" in f.facetKey else ""
        for cand_tag in {t for t in (label_slug, key_tail) if t}:
            facet_scores[cand_tag] = max(facet_scores.get(cand_tag, -10.0), f.score * f.confidence)

    normalized_genre_prefs: Dict[str, float] = {}
    for gk, gv in user_profile.genrePreferences.items():
        slug = _normalize_tag_slug(gk)
        if slug:
            normalized_genre_prefs[slug] = normalized_genre_prefs.get(slug, 0.0) + float(gv)

    for g in cprof.genres:
        g_norm = g.lower()
        g_slug = _normalize_tag_slug(g)
        gp = float(user_profile.genrePreferences.get(g_norm, 0.0))
        if gp == 0.0 and g_slug:
            gp = normalized_genre_prefs.get(g_slug, 0.0)
        pref = gp + float(facet_scores.get(g_slug or g_norm, 0.0)) * 0.5
        if pref > 0.1:
            score += min(1.8, pref * 0.45)
            matched.append(f"genre:{g_norm}")
        elif pref < -0.2:
            score += max(-1.8, pref * 0.45)

    # 2. Multi-dimensional semantic matches (themes, tone, narrative structure, characters, pacing, settings, regional)
    dim_pairs = [
        ("narrative", cprof.narrativeThemes + cprof.storyStructure, user_profile.narrativePreferences, 1.35),
        ("tone", cprof.emotionalTone, user_profile.tonalPreferences, 1.15),
        ("characters", cprof.characterDynamics, user_profile.characterDynamics, 1.10),
        ("setting", cprof.settings, user_profile.settingPreferences, 0.85),
    ]
    for dim_name, item_tags, pref_map, weight in dim_pairs:
        norm_map = {_normalize_tag_slug(pk): float(pv) for pk, pv in pref_map.items()}
        for t in item_tags:
            t_slug = _normalize_tag_slug(t)
            w = float(pref_map.get(t.lower(), norm_map.get(t_slug, 0.0)))
            if w > 0.15:
                contrib = min(1.5, w * weight)
                score += contrib
                matched.append(f"{dim_name}:{t}")
            elif w < -0.25:
                score -= min(1.5, abs(w) * weight)

    if cprof.pacing != "UNKNOWN":
        pw = float(user_profile.pacingPreferences.get(cprof.pacing.lower(), 0.0))
        if pw > 0.15:
            score += min(0.8, pw * 0.5)
            matched.append(f"pacing:{cprof.pacing.lower()}")
        elif pw < -0.25:
            score -= min(0.8, abs(pw) * 0.5)

    if cprof.regionalContext:
        r_slug = _normalize_tag_slug(cprof.regionalContext)
        rw = float(user_profile.regionalPreferences.get(cprof.regionalContext.lower(), user_profile.regionalPreferences.get(r_slug, 0.0)))
        if rw > 0.15:
            score += min(0.7, rw * 0.45)
            matched.append(f"region:{cprof.regionalContext}")
        elif rw < -0.25:
            score -= min(0.7, abs(rw) * 0.45)

    # 3. Disliked traits & avoidance soft penalties across all semantic dimensions
    norm_avoid = {_normalize_tag_slug(ak): float(av) for ak, av in user_profile.avoidancePreferences.items()}
    avoid_tags = set(
        cprof.genres
        + cprof.subgenres
        + cprof.narrativeThemes
        + cprof.emotionalTone
        + cprof.settings
        + cprof.storyStructure
        + cprof.characterDynamics
    )
    if cprof.pacing != "UNKNOWN":
        avoid_tags.add(cprof.pacing)
    if cprof.regionalContext:
        avoid_tags.add(cprof.regionalContext)
    for tag in avoid_tags:
        t_low = tag.lower()
        t_slug = _normalize_tag_slug(tag)
        avoid_w = float(user_profile.avoidancePreferences.get(t_low, norm_avoid.get(t_slug, 0.0)))
        if avoid_w > 0.1:
            score -= min(2.0, avoid_w * 0.8)

    # 4. Liked-title affinity bonus via cached media profiles
    for fb in user_profile.explicitTitleFeedback:
        if fb.reaction == "LIKE" and fb.genres:
            overlap = len(set(g.lower() for g in fb.genres) & set(g.lower() for g in cprof.genres))
            if overlap > 0:
                score += min(1.1, overlap * 0.4)
                if fb.title:
                    reasons.append(f"aligns with liked title {fb.title}")

    # 5. Muted series / session exposure fatigue
    if cprof.mediaKey in muted_keys:
        score -= 1.2
    exposures = int(session_exposure_counts.get(cprof.mediaKey, 0) or 0)
    if exposures > 0:
        score -= min(5, exposures) * 1.15

    # 6. Mild quality prior
    if candidate.imdbRating and candidate.imdbRating >= 7.0:
        score += min(0.6, (candidate.imdbRating - 6.8) * 0.2)

    if matched:
        reasons.insert(0, "matched " + ", ".join(matched[:3]))
    return round(score, 4), reasons, matched


_ENRICH_COOLDOWN_SEC = 300.0
_MAX_ENRICH_COOLDOWN_ENTRIES = 4096
_ENRICH_COOLDOWN_LOCK = threading.Lock()
_ENRICH_COOLDOWN_BY_REPO: Dict[int, Tuple[Any, Dict[Tuple[str, str], float]]] = {}


def _is_enrichment_deferred(repo: Any, media_key: str, meta_ver: str, now: float) -> bool:
    rid = id(repo)
    with _ENRICH_COOLDOWN_LOCK:
        entry = _ENRICH_COOLDOWN_BY_REPO.get(rid)
        if entry is None or entry[0]() is not repo:
            return False
        exp = entry[1].get((media_key, meta_ver))
        if exp is None:
            return False
        if now >= exp:
            entry[1].pop((media_key, meta_ver), None)
            return False
        return True


def _mark_enrichment_deferred(repo: Any, pairs: Sequence[Tuple[str, str]], now: float) -> None:
    if not pairs:
        return
    rid = id(repo)
    exp = now + _ENRICH_COOLDOWN_SEC
    with _ENRICH_COOLDOWN_LOCK:
        entry = _ENRICH_COOLDOWN_BY_REPO.get(rid)
        if entry is None or entry[0]() is not repo:
            def _cleanup(_ref: Any, key_id: int = rid) -> None:
                with _ENRICH_COOLDOWN_LOCK:
                    cur = _ENRICH_COOLDOWN_BY_REPO.get(key_id)
                    if cur is not None and cur[0]() is None:
                        _ENRICH_COOLDOWN_BY_REPO.pop(key_id, None)

            cache: Dict[Tuple[str, str], float] = {}
            _ENRICH_COOLDOWN_BY_REPO[rid] = (weakref.ref(repo, _cleanup), cache)
        else:
            cache = entry[1]
        if len(cache) + len(pairs) > _MAX_ENRICH_COOLDOWN_ENTRIES:
            cache.clear()
        for pair in pairs:
            cache[pair] = exp


def _rerank_with_mmr(
    scored: List[Tuple[RankedRecommendationItem, MediaContentProfileV2]],
    *,
    lam: float = 0.68,
    limit: int = 16,
) -> List[RankedRecommendationItem]:
    if not scored:
        return []
    pool = sorted(scored, key=lambda pair: pair[0].score, reverse=True)
    max_s = max(p[0].score for p in pool)
    min_s = min(p[0].score for p in pool)
    span = max(0.001, max_s - min_s)

    selected: List[Tuple[RankedRecommendationItem, MediaContentProfileV2]] = []
    remaining = list(pool)

    while remaining and len(selected) < limit:
        best_idx = 0
        best_val = -1e9
        for i, (item, prof) in enumerate(remaining):
            norm_rel = (item.score - min_s) / span
            max_sim = max(
                (_compute_profile_similarity(prof, sel_prof) for _, sel_prof in selected),
                default=0.0,
            )
            mmr = lam * norm_rel - (1.0 - lam) * max_sim
            if mmr > best_val:
                best_val = mmr
                best_idx = i
        selected.append(remaining.pop(best_idx))

    return [pair[0] for pair in selected]


async def compute_recommendations_v2(
    scope_key: str,
    req: RecommendationRequestV2,
) -> RecommendationResponseV2:
    """Orchestrates EI 2.0 cloud recommendations with Decision 1 scoring, MMR, and deterministic fallback."""
    repo = get_ei_repository()
    stored_user_profile = await asyncio.to_thread(repo.get_profile, scope_key)
    user_profile = stored_user_profile or req.seedProfile
    if stored_user_profile is not None and req.seedProfile is not None:
        merged_fb: Dict[str, Any] = {fb.mediaKey: fb for fb in stored_user_profile.explicitTitleFeedback}
        for seed_fb in req.seedProfile.explicitTitleFeedback:
            prev_fb = merged_fb.get(seed_fb.mediaKey)
            if prev_fb is None or seed_fb.updatedAtMs >= prev_fb.updatedAtMs:
                merged_fb[seed_fb.mediaKey] = seed_fb
        # If client seed explicitly omitted items after removing a reaction more recently, honor seed when fresher overall
        if req.seedProfile.updatedAtMs > stored_user_profile.updatedAtMs:
            user_profile = stored_user_profile.model_copy(
                update={
                    "explicitTitleFeedback": list(req.seedProfile.explicitTitleFeedback),
                    "facets": req.seedProfile.facets or stored_user_profile.facets,
                    "updatedAtMs": req.seedProfile.updatedAtMs,
                }
            )
        else:
            user_profile = stored_user_profile.model_copy(
                update={"explicitTitleFeedback": list(merged_fb.values())}
            )
    if user_profile is not None and not user_profile.scopeKey:
        user_profile.scopeKey = scope_key

    hidden_keys = set(req.hiddenKeys)
    muted_keys = set(req.mutedKeys)
    watch_history_set = set(req.watchHistoryKeys) | set(req.completedKeys or ())
    disliked_keys: Set[str] = set()
    liked_feedback = []
    if user_profile is not None:
        seen_fb_keys: Set[str] = set()
        for fb in sorted(user_profile.explicitTitleFeedback, key=lambda x: x.updatedAtMs, reverse=True):
            if fb.mediaKey in seen_fb_keys:
                continue
            seen_fb_keys.add(fb.mediaKey)
            if fb.reaction == "DISLIKE":
                disliked_keys.add(fb.mediaKey)
            elif fb.reaction == "LIKE" and fb.mediaKey not in hidden_keys:
                liked_feedback.append(fb)

    surface_scope: SurfaceScope = "LIBRARY" if (req.surfaceKey or "").strip().lower().startswith("library") else "MOVIES"

    # Filter hard exclusions and deduplicate candidate mediaKeys (first occurrence wins)
    eligible_candidates: List[MediaCatalogueItemInput] = []
    seen_candidate_keys: Set[str] = set()
    for cand in req.candidates:
        if cand.mediaKey in disliked_keys or cand.mediaKey in hidden_keys:
            continue
        if cand.mediaKey in seen_candidate_keys:
            continue
        seen_candidate_keys.add(cand.mediaKey)
        eligible_candidates.append(cand)

    # Batch-resolve anchor profiles (and candidate profiles when a personalized user profile exists).
    liked_by_key = {fb.mediaKey: fb for fb in liked_feedback}
    liked_anchor_keys = [fb.mediaKey for fb in liked_feedback[:4]] if req.completedKeys is None else []
    anchor_history_source = req.completedKeys if req.completedKeys is not None else req.watchHistoryKeys
    validated_history_keys = [
        wk for wk in anchor_history_source
        if wk not in disliked_keys and wk not in hidden_keys
    ]
    prioritized_history_keys = [wk for wk in validated_history_keys if wk in liked_by_key] + [
        wk for wk in validated_history_keys if wk not in liked_by_key
    ]
    history_anchor_keys = prioritized_history_keys[:6]
    candidate_lookup_keys = [c.mediaKey for c in eligible_candidates] if user_profile is not None else []
    lookup_keys = list(
        dict.fromkeys(candidate_lookup_keys + liked_anchor_keys + history_anchor_keys)
    )
    stored_profiles_map: Dict[str, MediaContentProfileV2] = (
        await asyncio.to_thread(repo.get_media_profiles_batch, lookup_keys)
        if lookup_keys
        else {}
    )

    gw = get_model_gateway()
    degraded = False
    profiles_by_key: Dict[str, MediaContentProfileV2] = {}
    items_to_enrich: List[MediaCatalogueItemInput] = []
    cloud_enrichment_budget = (
        4 if (req.useCloudModels and user_profile is not None and not gw.get_policy().globalPaused) else 0
    )

    enrich_now = time.monotonic()
    deferred_pairs: List[Tuple[str, str]] = []
    for item in eligible_candidates:
        stored = stored_profiles_map.get(item.mediaKey)
        if stored is not None:
            profiles_by_key[item.mediaKey] = stored
        elif cloud_enrichment_budget > 0 and len(item.synopsis.strip()) >= 40:
            meta_ver = compute_metadata_version(item)
            if len(items_to_enrich) < cloud_enrichment_budget and not _is_enrichment_deferred(
                repo, item.mediaKey, meta_ver, enrich_now
            ):
                items_to_enrich.append(item)
                deferred_pairs.append((item.mediaKey, meta_ver))
            else:
                deferred_pairs.append((item.mediaKey, meta_ver))
                profiles_by_key[item.mediaKey] = analyze_media_deterministic(item)
        else:
            profiles_by_key[item.mediaKey] = analyze_media_deterministic(item)

    if deferred_pairs:
        _mark_enrichment_deferred(repo, deferred_pairs, enrich_now)

    if items_to_enrich:
        enrich_sem = asyncio.Semaphore(4)

        async def _enrich_bounded(target: MediaCatalogueItemInput) -> MediaContentProfileV2:
            async with enrich_sem:
                prof, _, _ = await enrich_media_item(target, use_cloud_enrichment=True)
                return prof

        enrich_results = await asyncio.gather(
            *(_enrich_bounded(item) for item in items_to_enrich),
            return_exceptions=True,
        )
        for item, res in zip(items_to_enrich, enrich_results):
            if isinstance(res, Exception):
                logger.debug("Bounded enrichment fallback (%s): %s", item.mediaKey, type(res).__name__)
                degraded = True
                profiles_by_key[item.mediaKey] = analyze_media_deterministic(item)
            else:
                profiles_by_key[item.mediaKey] = res

    # Stage B: Deterministic + semantic match scoring
    det_scored: List[Tuple[MediaCatalogueItemInput, MediaContentProfileV2, float, List[str], List[str]]] = []
    for item in eligible_candidates:
        cprof = profiles_by_key[item.mediaKey]
        det_score, reasons, matched = _score_deterministic_candidate(
            item,
            cprof,
            user_profile,
            disliked_keys=disliked_keys,
            hidden_keys=hidden_keys,
            muted_keys=muted_keys,
            session_exposure_counts=req.sessionExposureCounts,
            surface_scope=surface_scope,
        )
        det_scored.append((item, cprof, det_score, reasons, matched))

    det_scored.sort(key=lambda x: x[2], reverse=True)
    shortlist = det_scored[:16]

    used_d1 = False
    used_cloud = False
    d1_fit_by_key: Dict[str, Tuple[float, float, float]] = {}  # (fit_norm, mismatch_prob, conf)
    gen_bonus_by_key: Dict[str, Tuple[float, str]] = {}

    should_call_models = (
        req.useCloudModels
        and bool(shortlist)
        and user_profile is not None
        and (bool(user_profile.facets) or bool(user_profile.explicitTitleFeedback))
        and not gw.get_policy().globalPaused
    )

    if should_call_models and user_profile is not None:
        # Build compact shared context for parallel Decision 1 & generative rerank scoring
        user_summary = {
            "surfaceScope": surface_scope,
            "summary": user_profile.summaryNarrative[:300],
            "likes": [fb.title for fb in user_profile.explicitTitleFeedback if fb.reaction == "LIKE"][:8],
            "dislikes": [fb.title for fb in user_profile.explicitTitleFeedback if fb.reaction == "DISLIKE"][:8],
            "genres": dict(list(user_profile.genrePreferences.items())[:10]),
            "narrative": dict(list(user_profile.narrativePreferences.items())[:8]),
            "tones": dict(list(user_profile.tonalPreferences.items())[:8]),
            "characters": dict(list(user_profile.characterDynamics.items())[:6]),
            "avoid": dict(list(user_profile.avoidancePreferences.items())[:6]),
        }
        cand_summaries = []
        questions: Dict[str, Any] = {}
        for idx, (item, cprof, _, _, _) in enumerate(shortlist):
            cand_summaries.append({
                "idx": idx,
                "mediaKey": item.mediaKey,
                "title": item.title[:80],
                "genres": cprof.genres[:5],
                "themes": cprof.narrativeThemes[:5],
                "tones": cprof.emotionalTone[:4],
                "pacing": cprof.pacing,
                "audience": cprof.audienceClass,
                "synopsis": item.synopsis[:220],
            })
            questions[f"fit_{idx}"] = DecisionQuestionScore(
                instructions=f"Based strictly on USER_PROFILE and candidate idx={idx} ('{item.title[:60]}'), rate overall taste and narrative fit.",
                criteria=[
                    "Poor fit or conflicts with avoidance/dislikes.",
                    "Weak fit with only tenuous overlap.",
                    "Moderate fit with some genre or tone alignment.",
                    "Strong fit matching multiple themes, tones, or narrative traits.",
                    "Exceptional fit deeply aligned with user profile.",
                ],
            )
            questions[f"mismatch_{idx}"] = DecisionQuestionNoul(
                instructions=f"Does candidate idx={idx} ('{item.title[:60]}') show signs of matching the user's explicit dislikes or avoidance traits?",
            )

        shared_input = json.dumps(
            {"USER_PROFILE": user_summary, "CANDIDATES": cand_summaries},
            ensure_ascii=False,
        )
        seed_sig = (
            hashlib.sha256(
                json.dumps(user_profile.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()[:12]
        )

        async def _run_d1() -> Tuple[Dict[str, Tuple[float, float, float]], bool, bool]:
            local_fits: Dict[str, Tuple[float, float, float]] = {}
            try:
                d1_cache = gw.make_cache_key(
                    "d1_rec",
                    {
                        "scope": scope_key,
                        "surface": req.surfaceKey,
                        "pver": user_profile.profileVersion,
                        "seedSig": seed_sig,
                        "cands": [[c[0].mediaKey, compute_metadata_version(c[0])] for c in shortlist],
                    },
                )
                d1_resp = await gw.decide(
                    options=GatewayRequestOptions(
                        task="decision_validation",
                        priority=TaskPriority.USER_UNDERSTANDING,
                        cacheKey=d1_cache,
                        cacheTtlSec=180.0,
                    ),
                    shared_input=shared_input,
                    questions=questions,
                )
                policy = gw.get_policy()
                for idx, (item, _, _, _, _) in enumerate(shortlist):
                    a_fit = d1_resp.answers.get(f"fit_{idx}")
                    a_mis = d1_resp.answers.get(f"mismatch_{idx}")
                    fit_score = (float(a_fit.score or 0.0) / 4.0) if a_fit else 0.5
                    fit_conf = float(a_fit.confidence) if a_fit else 0.0
                    mis_prob = float(a_mis.noul or 0.1) if a_mis else 0.1
                    if fit_conf >= policy.decision1FitConfidenceMin or mis_prob >= 0.65:
                        local_fits[item.mediaKey] = (round(fit_score, 3), round(mis_prob, 3), round(fit_conf, 3))
                return local_fits, True, False
            except GatewayError as exc:
                logger.debug("Decision 1 candidate scoring fallback (%s): %s", scope_key, exc.kind.value)
                return {}, False, True
            except Exception as exc:
                logger.debug("Decision 1 candidate scoring error: %s", type(exc).__name__)
                return {}, False, True

        async def _run_rerank() -> Tuple[Dict[str, Tuple[float, str]], bool, bool]:
            local_bonuses: Dict[str, Tuple[float, str]] = {}
            try:
                rec_cache = gw.make_cache_key(
                    "gen_rec",
                    {
                        "scope": scope_key,
                        "surface": req.surfaceKey,
                        "pver": user_profile.profileVersion,
                        "seedSig": seed_sig,
                        "cands": [[c[0].mediaKey, compute_metadata_version(c[0])] for c in shortlist[:10]],
                    },
                )
                gen_prompt = json.dumps({"USER_PROFILE": user_summary, "CANDIDATES": cand_summaries[:10]}, ensure_ascii=False)
                gen_res = await gw.generate_structured(
                    options=GatewayRequestOptions(
                        task="recommendation_reasoning",
                        priority=TaskPriority.USER_UNDERSTANDING,
                        enforceWallClockDeadline=True,
                        cacheKey=rec_cache,
                        cacheTtlSec=180.0,
                    ),
                    system_instruction=(
                        "You are Laterbox's Recommendation Orchestrator. Score deeper narrative, tonal, and character fit "
                        "beyond genre labels for the listed candidates (-1.5 to +2.5 bonus) with a short internal technical reason. "
                        "Never boost disliked titles or fabricate metadata. Return JSON {adjustments: [{mediaKey, bonus, reason}]}."
                    ),
                    contents=[{"role": "user", "parts": [{"text": gen_prompt}]}],
                    response_schema_model=_GenerativeRerankResponse,
                    temperature=0.15,
                    max_output_tokens=650,
                )
                if isinstance(gen_res.parsedJson, dict):
                    parsed = _GenerativeRerankResponse.model_validate(gen_res.parsedJson)
                    for adj in parsed.adjustments:
                        local_bonuses[adj.mediaKey] = (float(adj.bonus), adj.reason)
                    return local_bonuses, True, False
                return local_bonuses, False, False
            except GatewayError:
                return {}, False, True
            except Exception:
                return {}, False, True

        (d1_fit_by_key, used_d1, deg_d1), (gen_bonus_by_key, used_cloud, deg_gen) = await asyncio.gather(
            _run_d1(),
            _run_rerank(),
        )
        degraded = degraded or deg_d1 or deg_gen

    # Stage D: Orchestrate final scores reproducibly
    ranked_pairs: List[Tuple[RankedRecommendationItem, MediaContentProfileV2]] = []
    for item, cprof, det_score, reasons, matched in det_scored:
        d1_entry = d1_fit_by_key.get(item.mediaKey)
        d1_fit = d1_entry[0] if d1_entry else None
        d1_mis = d1_entry[1] if d1_entry else None
        d1_conf = d1_entry[2] if d1_entry else 0.0
        gen_bonus, gen_reason = gen_bonus_by_key.get(item.mediaKey, (0.0, ""))

        final_score = det_score + gen_bonus
        if d1_fit is not None:
            final_score += (d1_fit - 0.5) * 3.0
        if d1_mis is not None and d1_mis >= 0.65:
            final_score -= d1_mis * 2.5

        combined_reason = "; ".join([r for r in [gen_reason, *reasons] if r])[:240]
        ranked_item = RankedRecommendationItem(
            mediaKey=item.mediaKey,
            score=round(final_score, 4),
            deterministicScore=round(det_score, 4),
            decision1FitScore=d1_fit,
            decision1MismatchProb=d1_mis,
            semanticBoost=round(gen_bonus, 3),
            confidence=round(max(cprof.confidence, d1_conf), 3),
            internalReason=combined_reason,
            matchedDimensions=matched[:6],
        )
        ranked_pairs.append((ranked_item, cprof))

    # 1. Picked For You (MMR diversified, high relevance, prefer unwatched when sufficient candidates exist)
    unwatched_pairs = [(r, p) for r, p in ranked_pairs if r.mediaKey not in watch_history_set]
    picked_source = unwatched_pairs if len(unwatched_pairs) >= 4 else ranked_pairs
    picked_for_you = _rerank_with_mmr(picked_source, lam=0.66, limit=14)

    # 2. Because You Watched groups anchored strictly on completed / explicitly watched titles when completedKeys is supplied.
    anchor_pool: List[Tuple[str, str, MediaContentProfileV2]] = []
    seen_anchor_keys: Set[str] = set()
    candidates_by_key = {c.mediaKey: c for c in req.candidates}

    for wkey in prioritized_history_keys[:6]:
        if wkey in seen_anchor_keys:
            continue
        cand = candidates_by_key.get(wkey)
        ap = stored_profiles_map.get(wkey) or profiles_by_key.get(wkey) or (analyze_media_deterministic(cand) if cand else None)
        if ap is not None:
            seen_anchor_keys.add(wkey)
            anchor_pool.append((wkey, liked_by_key.get(wkey).title if wkey in liked_by_key and liked_by_key[wkey].title else (ap.title or wkey), ap))

    if req.completedKeys is None and len(anchor_pool) < 2:
        for fb in liked_feedback[:6]:
            if fb.mediaKey in seen_anchor_keys or fb.mediaKey in disliked_keys or fb.mediaKey in hidden_keys:
                continue
            ap = stored_profiles_map.get(fb.mediaKey) or profiles_by_key.get(fb.mediaKey)
            if ap is None and fb.mediaKey in candidates_by_key:
                ap = analyze_media_deterministic(candidates_by_key[fb.mediaKey])
            if ap is None and fb.genres:
                ap = analyze_media_deterministic(
                    MediaCatalogueItemInput(mediaKey=fb.mediaKey, title=fb.title or fb.mediaKey, genres=fb.genres)
                )
            if ap is not None:
                seen_anchor_keys.add(fb.mediaKey)
                anchor_pool.append((fb.mediaKey, fb.title or ap.title or fb.mediaKey, ap))

    byw_groups: List[BecauseYouWatchedGroupResponse] = []
    used_byw_keys: Set[str] = set()
    for ak, atitle, aprof in anchor_pool:
        if len(byw_groups) >= 2:
            break
        sim_scored: List[Tuple[RankedRecommendationItem, MediaContentProfileV2]] = []
        for ranked_item, cprof in ranked_pairs:
            if (
                ranked_item.mediaKey == ak
                or ranked_item.mediaKey in disliked_keys
                or ranked_item.mediaKey in hidden_keys
                or ranked_item.mediaKey in watch_history_set
                or ranked_item.mediaKey in used_byw_keys
            ):
                continue
            sim = _compute_profile_similarity(aprof, cprof)
            same_franchise = bool(aprof.franchiseStem and aprof.franchiseStem == cprof.franchiseStem)
            min_sim = 0.14 if same_franchise else 0.18
            if sim < min_sim:
                continue
            combined = sim * 5.0 + max(0.0, ranked_item.score) * 0.25
            item_copy = ranked_item.model_copy(
                update={
                    "score": round(combined, 4),
                    "internalReason": f"similarity={sim:.2f} to {atitle}; {ranked_item.internalReason}".strip("; "),
                }
            )
            sim_scored.append((item_copy, cprof))
        if sim_scored:
            byw_items = _rerank_with_mmr(sim_scored, lam=0.72, limit=10)
            used_byw_keys.update(item.mediaKey for item in byw_items)
            byw_groups.append(
                BecauseYouWatchedGroupResponse(
                    anchorMediaKey=ak,
                    anchorTitle=atitle,
                    items=byw_items,
                )
            )

    # 3. Surprise Me (controlled adjacent exploration: avoid exact repeats & disliked items)
    picked_keys = {p.mediaKey for p in picked_for_you[:4]}
    surprise_pool = [
        (r, p) for r, p in ranked_pairs
        if r.mediaKey not in picked_keys and r.mediaKey not in watch_history_set and r.score > -2.0
    ]
    surprise_item: Optional[RankedRecommendationItem] = None
    if surprise_pool:
        # Favor moderate-to-high quality titles from adjacent subgenres/themes
        surprise_pool.sort(key=lambda pair: (pair[0].confidence * 1.5 + max(-0.5, pair[0].score * 0.35)), reverse=True)
        surprise_item = surprise_pool[min(len(surprise_pool) - 1, 2 if len(surprise_pool) > 3 else 0)][0]

    # 4. Recently Added (strictly chronological freshness primary, EI mild tie-break only)
    ranked_map = {r.mediaKey: r for r, _ in ranked_pairs}
    recent_candidates = sorted(
        eligible_candidates,
        key=lambda c: (c.addedAtMs, c.releaseDate, ranked_map.get(c.mediaKey).score if ranked_map.get(c.mediaKey) else 0.0),
        reverse=True,
    )
    recently_added = [ranked_map[c.mediaKey] for c in recent_candidates[:14] if c.mediaKey in ranked_map]

    return RecommendationResponseV2(
        rankingVersion=RANKING_VERSION,
        profileVersion=user_profile.profileVersion if user_profile else 0,
        usedCloudModel=used_cloud,
        usedDecision1=used_d1,
        degradedToDeterministic=degraded,
        pickedForYou=picked_for_you,
        becauseYouWatchedGroups=byw_groups,
        surpriseMe=surprise_item,
        recentlyAdded=recently_added,
        enrichedProfiles=[profiles_by_key[p.mediaKey] for p in picked_for_you[:8] if p.mediaKey in profiles_by_key],
    )
