"""Cloud Recommendation & Homepage Composition Engine (EI 3.0).

Uses:
- Sharded cloud catalog retrieval (`ei.v3_catalog`) instead of client-supplied 120-item lists
- `UserUnderstandingProfileV3` + recent feedback outcomes
- `homepage_composition` Gemini route (`gemini-3.5-flash-lite`) for contextual rail composition & selection
- `decision_validation` (`gemini-decision-1`) to verify fit & constraint compliance
- Persisted Firestore snapshots (`meta/snapshot`) with stale-while-revalidate & distributed single-flight leases
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import time
import uuid
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ei.v3_catalog import (
    get_top_rated_catalog_records,
    is_cam_or_low_quality_title,
    is_record_eligible_for_recommendation,
    rank_top_rated,
    retrieve_candidates_for_user,
    retrieve_exploration_candidates_for_user,
    retrieve_similar_candidates_for_anchor,
)
from ei.v3_models import (
    CatalogRecordV3,
    ComposeRequestV3,
    ComposeResponseV3,
    HomepageCompositionV3,
    HomepageRailItemV3,
    HomepageRailV3,
    NextBestWatchDecisionV3,
    TonightsPickV3,
)
from ei.v3_regional import recommendation_origin_bucket, recommendation_origin_preference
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


_ORIGIN_DIVERSITY_STRATEGIES = {
    "picked_for_you",
    "session_recommendations",
    "discover_something_new",
    "explore_different_genre",
    "hidden_gems",
    "similar_themes",
    "trending_in_interests",
}
_MAX_UNSUPPORTED_ORIGIN_PER_RAIL = 4


_POLICY_VERSION = "v3.4-rail-coverage"
_EXPERIMENT_ID = "ei_v3_nbw_t3"

_BACKGROUND_SWR_TASKS: Set[asyncio.Task[Any]] = set()
_ACTIVE_SWR_SCOPES: Set[str] = set()

_UNGROUNDED_WATCH_CLAIM_PHRASES = (
    "because you watched",
    "you watched",
    "you loved",
    "you completed",
    "you followed",
    "you finished",
    "since you loved",
    "since you watched",
    "since you finished",
    "since you completed",
    "since you followed",
    "you rewatched",
    "you've watched",
    "based on your watch history",
)
_UNGROUNDED_EPISODE_CLAIM_PHRASES = (
    "new episode",
    "latest episode",
    "just dropped",
    "just aired",
    "episode just",
)


class _GeminiRailPlan(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=120)
    strategy: str = Field(default="picked_for_you", max_length=64)
    reasoning: str = Field(default="", max_length=260)
    anchorMediaKey: Optional[str] = Field(default=None, max_length=160)
    mediaKeys: List[str] = Field(default_factory=list, max_length=24)

    @model_validator(mode="before")
    @classmethod
    def _coerce_rail_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        raw_title = str(out.get("title") or "").strip()[:120]
        raw_strat = str(out.get("strategy") or "picked_for_you").strip()[:64] or "picked_for_you"
        raw_id = str(out.get("id") or out.get("railId") or out.get("rail_id") or "").strip()
        if not raw_id:
            derived = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in (raw_title or raw_strat).lower()).strip("_")
            raw_id = derived[:64] or "rail"
        out["id"] = raw_id[:64]
        if raw_title:
            out["title"] = raw_title
        out["strategy"] = raw_strat
        if out.get("reasoning") is None:
            out["reasoning"] = ""
        else:
            out["reasoning"] = str(out["reasoning"]).strip()[:260]
        anchor = out.get("anchorMediaKey")
        if anchor is not None:
            clean_anchor = str(anchor).strip()[:160]
            out["anchorMediaKey"] = clean_anchor or None
        raw_keys = out.get("mediaKeys")
        if raw_keys is None and isinstance(out.get("items"), list):
            raw_keys = [
                (it.get("mediaKey") if isinstance(it, dict) else it)
                for it in out["items"]
            ]
        if isinstance(raw_keys, list):
            out["mediaKeys"] = [str(k).strip() for k in raw_keys if k is not None and str(k).strip()][:24]
        return out


class _GeminiHomepagePlanCore(BaseModel):
    model_config = ConfigDict(extra="ignore")

    rails: List[_GeminiRailPlan] = Field(default_factory=list, max_length=8)
    surpriseMediaKey: Optional[str] = Field(default=None, max_length=160)
    surpriseReason: str = Field(default="", max_length=220)

    @model_validator(mode="before")
    @classmethod
    def _coerce_plan_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if isinstance(out.get("rails"), list):
            out["rails"] = out["rails"][:8]
        if out.get("surpriseMediaKey") is not None:
            clean_sk = str(out["surpriseMediaKey"]).strip()[:160]
            out["surpriseMediaKey"] = clean_sk or None
        if out.get("surpriseReason") is None:
            out["surpriseReason"] = ""
        else:
            out["surpriseReason"] = str(out["surpriseReason"]).strip()[:220]
        return out


class _GeminiHomepagePlan(_GeminiHomepagePlanCore):
    nextBestWatchKey: Optional[str] = Field(default=None, max_length=160)
    nextBestWatchReason: str = Field(default="", max_length=220)
    tonightsThreeKeys: List[str] = Field(default_factory=list, max_length=3)
    tonightsThreeReasons: List[str] = Field(default_factory=list, max_length=3)
    tonightsBackupKeys: List[str] = Field(default_factory=list, max_length=3)
    tonightsBackupReasons: List[str] = Field(default_factory=list, max_length=3)

    @model_validator(mode="before")
    @classmethod
    def _coerce_extended_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if out.get("nextBestWatchKey") is not None:
            out["nextBestWatchKey"] = str(out["nextBestWatchKey"]).strip()[:160] or None
        if out.get("nextBestWatchReason") is None:
            out["nextBestWatchReason"] = ""
        else:
            out["nextBestWatchReason"] = str(out["nextBestWatchReason"]).strip()[:220]
        for keys_field, reasons_field in (
            ("tonightsThreeKeys", "tonightsThreeReasons"),
            ("tonightsBackupKeys", "tonightsBackupReasons"),
        ):
            raw_keys = out.get(keys_field)
            raw_reasons = out.get(reasons_field)
            if keys_field in out and raw_keys is None:
                out[keys_field] = []
            if reasons_field in out and raw_reasons is None:
                out[reasons_field] = []
            has_keys = isinstance(raw_keys, list)
            has_reasons = isinstance(raw_reasons, list)
            if has_keys or has_reasons:
                reasons_list = raw_reasons if has_reasons else []
                if has_keys:
                    norm_keys: List[str] = []
                    norm_reasons: List[str] = []
                    seen_keys: Set[str] = set()
                    for idx, raw_k in enumerate(raw_keys):
                        if raw_k is None:
                            continue
                        k = str(raw_k).strip()[:220]
                        if not k or k in seen_keys:
                            continue
                        seen_keys.add(k)
                        raw_r = reasons_list[idx] if idx < len(reasons_list) else None
                        r = "" if raw_r is None else str(raw_r).strip()[:220]
                        norm_keys.append(k)
                        if has_reasons:
                            norm_reasons.append(r)
                        if len(norm_keys) >= 3:
                            break
                    out[keys_field] = norm_keys
                    if has_reasons:
                        out[reasons_field] = norm_reasons
                    elif reasons_field in out and raw_reasons is None:
                        out[reasons_field] = [""] * len(norm_keys)
                else:
                    out[reasons_field] = [
                        "" if x is None else str(x).strip()[:220]
                        for x in reasons_list[:3]
                    ]
        return out


def _best_stream_status(rec: CatalogRecordV3) -> str:
    if any(p.streamStatus == "PLAYABLE" for p in rec.providers.values()):
        return "PLAYABLE"
    if rec.providers and all(p.streamStatus == "UNAVAILABLE" for p in rec.providers.values()):
        return "UNAVAILABLE"
    return "UNKNOWN"


def _deterministic_evidence_reason(
    rec: CatalogRecordV3,
    *,
    profile: Optional[Any],
    personalized: bool,
    watchlist_keys: Set[str],
    has_new_episode: bool,
) -> Tuple[str, str]:
    primary_genre = rec.genres[0] if rec.genres else (rec.format.title() or "pick")
    if has_new_episode:
        return f"New episode available for {rec.title[:60]}.", "new_episode"
    if personalized and profile is not None:
        if rec.mediaKey in watchlist_keys or (rec.canonicalId and rec.canonicalId in watchlist_keys):
            return "Ready on your watchlist for tonight.", "watchlist"
        dims = _matched_dimensions_for_record(rec, profile)
        human_dims: List[str] = []
        seen_dim: Set[str] = set()
        for d in dims:
            lbl = _humanize_dimension_label(d)
            if lbl and lbl.lower() not in seen_dim:
                seen_dim.add(lbl.lower())
                human_dims.append(lbl)
        if human_dims:
            return f"Matches your {' & '.join(human_dims[:2])} taste.", "taste_match"
        if rec.imdbRating and rec.imdbRating >= 7.5:
            return f"Highly rated {primary_genre} ({rec.imdbRating:.1f}) fit for your queue.", "top_rated"
        return f"Strong {primary_genre} pick from our catalogue.", "catalogue_popular"

    # Non-personalized copy: NEVER make personal user-specific claims
    if rec.imdbRating and rec.imdbRating >= 7.8:
        return f"Top-rated {primary_genre} ({rec.imdbRating:.1f}) on Laterbox.", "top_rated"
    return f"Popular {primary_genre} pick on Laterbox right now.", "catalogue_popular"


def _validate_or_fallback_reason(
    raw_reason: str,
    rec: CatalogRecordV3,
    *,
    profile: Optional[Any],
    personalized: bool,
    completed_keys: Set[str],
    watchlist_keys: Set[str],
    has_watch_evidence: bool,
    verified_episode_keys: Set[str],
) -> Tuple[str, str]:
    has_new_ep = rec.mediaKey in verified_episode_keys or (bool(rec.canonicalId) and rec.canonicalId in verified_episode_keys)
    clean = (raw_reason or "").strip()
    low = clean.lower()

    if not personalized:
        det_reason, det_ev = _deterministic_evidence_reason(
            rec,
            profile=None,
            personalized=False,
            watchlist_keys=set(),
            has_new_episode=has_new_ep,
        )
        return det_reason, det_ev

    ungrounded = False
    if len(clean) < 10:
        ungrounded = True
    elif any(p in low for p in _UNGROUNDED_WATCH_CLAIM_PHRASES) and not (has_watch_evidence or completed_keys):
        ungrounded = True
    elif any(p in low for p in _UNGROUNDED_EPISODE_CLAIM_PHRASES) and not has_new_ep:
        ungrounded = True
    elif ("your watchlist" in low or "on your list" in low) and not (
        rec.mediaKey in watchlist_keys or (rec.canonicalId and rec.canonicalId in watchlist_keys)
    ):
        ungrounded = True

    if ungrounded:
        return _deterministic_evidence_reason(
            rec,
            profile=profile,
            personalized=True,
            watchlist_keys=watchlist_keys,
            has_new_episode=has_new_ep,
        )

    ev_type = "model_grounded"
    if has_new_ep and ("episode" in low):
        ev_type = "new_episode"
    elif rec.mediaKey in watchlist_keys or (rec.canonicalId and rec.canonicalId in watchlist_keys):
        ev_type = "watchlist"
    elif _matched_dimensions_for_record(rec, profile):
        ev_type = "taste_match"
    return clean[:240], ev_type


def _to_nbw_decision(
    rec: CatalogRecordV3,
    *,
    reason: str,
    evidence_type: str,
    confidence: float,
    score: float,
) -> NextBestWatchDecisionV3:
    return NextBestWatchDecisionV3(
        mediaKey=rec.mediaKey,
        canonicalId=rec.canonicalId or rec.mediaKey,
        title=rec.title,
        posterUrl=rec.posterUrl,
        backdropUrl=rec.backdropUrl,
        kind=rec.format,
        runtimeMinutes=rec.runtimeMinutes,
        genres=rec.genres[:6],
        moodTags=rec.themes[:6],
        streamStatus=_best_stream_status(rec),  # type: ignore[arg-type]
        whyThisReason=reason[:240],
        evidenceType=evidence_type,
        confidence=round(max(0.0, min(1.0, confidence)), 3),
        score=round(float(score), 3),
    )


def _to_tonights_pick(
    rec: CatalogRecordV3,
    *,
    slot_role: str,
    reason_tag: str,
    reason: str,
    evidence_type: str,
    confidence: float,
    score: float,
) -> TonightsPickV3:
    return TonightsPickV3(
        mediaKey=rec.mediaKey,
        canonicalId=rec.canonicalId or rec.mediaKey,
        title=rec.title,
        posterUrl=rec.posterUrl,
        backdropUrl=rec.backdropUrl,
        kind=rec.format,
        runtimeMinutes=rec.runtimeMinutes,
        genres=rec.genres[:6],
        moodTags=rec.themes[:6],
        streamStatus=_best_stream_status(rec),  # type: ignore[arg-type]
        whyThisReason=reason[:240],
        evidenceType=evidence_type,
        confidence=round(max(0.0, min(1.0, confidence)), 3),
        score=round(float(score), 3),
        slotRole=slot_role,
        reasonTag=reason_tag,
    )


def _build_next_best_watch_and_tonights_picks(
    *,
    candidates: List[CatalogRecordV3],
    candidates_by_key: Dict[str, CatalogRecordV3],
    gemini_plan: Optional[_GeminiHomepagePlan],
    profile: Optional[Any],
    personalized: bool,
    excluded_keys: Set[str],
    d1_rejected: Set[str],
    d1_fit_scores: Dict[str, float],
    completed_keys: Set[str],
    watchlist_keys: Set[str],
    has_watch_evidence: bool,
    verified_episode_keys: Set[str],
) -> Tuple[Optional[NextBestWatchDecisionV3], List[TonightsPickV3], List[TonightsPickV3]]:
    """Builds Next Best Watch, Tonight's 3 (diverse), and 3 distinct backups from the already-retrieved pool."""
    eligible_all = [
        c
        for c in candidates
        if c.mediaKey not in excluded_keys
        and c.canonicalId not in excluded_keys
        and c.mediaKey not in d1_rejected
        and c.canonicalId not in d1_rejected
    ]
    eligible = [c for c in eligible_all if not is_cam_or_low_quality_title(c.title)] or eligible_all
    if not eligible:
        return None, [], []

    def _base_score(rec: CatalogRecordV3) -> float:
        bounded_pop = min(0.45, math.log1p(max(0.0, float(rec.popularityScore or 0.0))) / 8.0)
        s = bounded_pop + float(rec.imdbRating or 6.5) * 0.5
        if personalized and profile is not None:
            s += len(_matched_dimensions_for_record(rec, profile)) * 0.85
            if rec.mediaKey in watchlist_keys or (rec.canonicalId and rec.canonicalId in watchlist_keys):
                s += 0.6
        if rec.mediaKey in d1_fit_scores:
            s += d1_fit_scores[rec.mediaKey] * 1.4
        if _best_stream_status(rec) == "PLAYABLE":
            s += 0.35
        return s

    ranked = sorted(eligible, key=_base_score, reverse=True)

    def _is_dup(rec: CatalogRecordV3, seen_m: Set[str], seen_c: Set[str], seen_t: Set[str]) -> bool:
        nt = _norm_title_key(rec.title)
        return (
            rec.mediaKey in seen_m
            or (bool(rec.canonicalId) and rec.canonicalId in seen_c)
            or (bool(nt) and nt in seen_t)
        )

    def _mark(rec: CatalogRecordV3, seen_m: Set[str], seen_c: Set[str], seen_t: Set[str]) -> None:
        seen_m.add(rec.mediaKey)
        if rec.canonicalId:
            seen_c.add(rec.canonicalId)
        nt = _norm_title_key(rec.title)
        if nt:
            seen_t.add(nt)

    # 1. Next Best Watch
    nbw_rec: Optional[CatalogRecordV3] = None
    nbw_raw_reason = ""
    if personalized and gemini_plan and gemini_plan.nextBestWatchKey:
        cand = candidates_by_key.get(gemini_plan.nextBestWatchKey)
        if cand is not None and cand.mediaKey not in excluded_keys and cand.mediaKey not in d1_rejected:
            nbw_rec = cand
            nbw_raw_reason = gemini_plan.nextBestWatchReason
    if nbw_rec is None:
        nbw_rec = ranked[0]

    nbw_reason, nbw_ev = _validate_or_fallback_reason(
        nbw_raw_reason,
        nbw_rec,
        profile=profile,
        personalized=personalized,
        completed_keys=completed_keys,
        watchlist_keys=watchlist_keys,
        has_watch_evidence=has_watch_evidence,
        verified_episode_keys=verified_episode_keys,
    )
    nbw_conf = d1_fit_scores.get(nbw_rec.mediaKey, 0.84 if personalized else 0.58)
    nbw = _to_nbw_decision(
        nbw_rec,
        reason=nbw_reason,
        evidence_type=nbw_ev,
        confidence=nbw_conf,
        score=_base_score(nbw_rec),
    )

    # 2. Tonight's 3 (distinct picks with genre/format variety)
    used_m: Set[str] = set()
    used_c: Set[str] = set()
    used_t: Set[str] = set()
    primary_genres_used: Set[str] = set()
    tonights_three: List[TonightsPickV3] = []
    slot_roles = ["tonight_anchor", "mood_fit", "wild_card"]
    reason_tags = ["top_pick", "quick_watch", "discovery"]

    def _append_t3(rec: CatalogRecordV3, raw_r: str) -> None:
        idx = len(tonights_three)
        reason_txt, ev_t = _validate_or_fallback_reason(
            raw_r,
            rec,
            profile=profile,
            personalized=personalized,
            completed_keys=completed_keys,
            watchlist_keys=watchlist_keys,
            has_watch_evidence=has_watch_evidence,
            verified_episode_keys=verified_episode_keys,
        )
        role = slot_roles[min(idx, len(slot_roles) - 1)]
        tag = reason_tags[min(idx, len(reason_tags) - 1)]
        if rec.runtimeMinutes is not None and 0 < rec.runtimeMinutes <= 105 and idx > 0:
            tag = "quick_watch"
        elif ev_t == "watchlist":
            tag = "watchlist"
        elif ev_t == "new_episode":
            tag = "new_episode"
        elif not personalized:
            tag = "popular" if idx == 0 else ("top_rated" if idx == 1 else "fresh_pick")
        tonights_three.append(
            _to_tonights_pick(
                rec,
                slot_role=role,
                reason_tag=tag,
                reason=reason_txt,
                evidence_type=ev_t,
                confidence=d1_fit_scores.get(rec.mediaKey, 0.8 if personalized else 0.55),
                score=_base_score(rec),
            )
        )
        _mark(rec, used_m, used_c, used_t)
        if rec.genres:
            primary_genres_used.add(rec.genres[0].lower())

    if personalized and gemini_plan and gemini_plan.tonightsThreeKeys:
        for i, mk in enumerate(gemini_plan.tonightsThreeKeys):
            if len(tonights_three) >= 3:
                break
            cand = candidates_by_key.get(mk)
            if cand is None or cand.mediaKey in excluded_keys or cand.mediaKey in d1_rejected:
                continue
            if _is_dup(cand, used_m, used_c, used_t):
                continue
            raw_r = gemini_plan.tonightsThreeReasons[i] if i < len(gemini_plan.tonightsThreeReasons) else ""
            _append_t3(cand, raw_r)

    # First fill pass prefers distinct primary genres for variety
    if len(tonights_three) < 3:
        for cand in ranked:
            if len(tonights_three) >= 3:
                break
            if _is_dup(cand, used_m, used_c, used_t):
                continue
            pg = cand.genres[0].lower() if cand.genres else ""
            if pg and pg in primary_genres_used:
                continue
            _append_t3(cand, "")
    # Second fill pass relaxes genre uniqueness if pool is small
    if len(tonights_three) < 3:
        for cand in ranked:
            if len(tonights_three) >= 3:
                break
            if _is_dup(cand, used_m, used_c, used_t):
                continue
            _append_t3(cand, "")

    # 3. Tonight's Backups (up to 3 distinct swap picks NOT in Tonight's 3 or NBW)
    backup_used_m = set(used_m)
    backup_used_c = set(used_c)
    backup_used_t = set(used_t)
    _mark(nbw_rec, backup_used_m, backup_used_c, backup_used_t)
    tonights_backups: List[TonightsPickV3] = []

    def _append_backup(rec: CatalogRecordV3, raw_r: str) -> None:
        reason_txt, ev_t = _validate_or_fallback_reason(
            raw_r,
            rec,
            profile=profile,
            personalized=personalized,
            completed_keys=completed_keys,
            watchlist_keys=watchlist_keys,
            has_watch_evidence=has_watch_evidence,
            verified_episode_keys=verified_episode_keys,
        )
        tonights_backups.append(
            _to_tonights_pick(
                rec,
                slot_role="backup",
                reason_tag="swap_option" if personalized else "popular",
                reason=reason_txt,
                evidence_type=ev_t,
                confidence=d1_fit_scores.get(rec.mediaKey, 0.74 if personalized else 0.52),
                score=_base_score(rec),
            )
        )
        _mark(rec, backup_used_m, backup_used_c, backup_used_t)

    if personalized and gemini_plan and gemini_plan.tonightsBackupKeys:
        for i, mk in enumerate(gemini_plan.tonightsBackupKeys):
            if len(tonights_backups) >= 3:
                break
            cand = candidates_by_key.get(mk)
            if cand is None or cand.mediaKey in excluded_keys or cand.mediaKey in d1_rejected:
                continue
            if _is_dup(cand, backup_used_m, backup_used_c, backup_used_t):
                continue
            raw_r = gemini_plan.tonightsBackupReasons[i] if i < len(gemini_plan.tonightsBackupReasons) else ""
            _append_backup(cand, raw_r)

    if len(tonights_backups) < 3:
        for cand in ranked:
            if len(tonights_backups) >= 3:
                break
            if _is_dup(cand, backup_used_m, backup_used_c, backup_used_t):
                continue
            _append_backup(cand, "")

    return nbw, tonights_three, tonights_backups


def _schedule_background_swr_refresh(scope_key: str, req: ComposeRequestV3) -> bool:
    """Schedules a bounded non-blocking SWR refresh protected by single-flight tracking and refresh lease."""
    if scope_key in _ACTIVE_SWR_SCOPES:
        return False
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return False

    refresh_req = req.model_copy(update={"refresh": True})
    _ACTIVE_SWR_SCOPES.add(scope_key)

    async def _runner() -> None:
        try:
            # Yield immediately so the caller returns STALE snapshot before background refresh begins.
            await asyncio.sleep(0)
            await compose_homepage_v3(scope_key, refresh_req)
        except Exception as exc:
            logger.debug("Background SWR refresh failed (%s): %s", scope_key, type(exc).__name__)
        finally:
            _ACTIVE_SWR_SCOPES.discard(scope_key)

    task = loop.create_task(_runner())
    _BACKGROUND_SWR_TASKS.add(task)
    task.add_done_callback(lambda t: _BACKGROUND_SWR_TASKS.discard(t))
    return True


_PROFILE_POS_KEYS_CACHE: Dict[int, Tuple[Any, frozenset[str]]] = {}


def _get_profile_pos_keys(profile: Any) -> frozenset[str]:
    pid = id(profile)
    cached = _PROFILE_POS_KEYS_CACHE.get(pid)
    if cached is not None and cached[0] is profile:
        return cached[1]
    pos_keys = frozenset(
        {
            *(k.lower() for k, v in (getattr(profile, "longTermInterests", None) or {}).items() if v > 0.2),
            *(k.lower() for k, v in (getattr(profile, "recentInterests", None) or {}).items() if v > 0.2),
            *(k.lower() for k, v in (getattr(profile, "explicitPreferences", None) or {}).items() if v > 0.2),
        }
    )
    if len(_PROFILE_POS_KEYS_CACHE) >= 256:
        _PROFILE_POS_KEYS_CACHE.clear()
    _PROFILE_POS_KEYS_CACHE[pid] = (profile, pos_keys)
    return pos_keys


def _matched_dimensions_for_record(
    rec: CatalogRecordV3,
    profile: Optional[Any],
) -> List[str]:
    if profile is None:
        return []
    dims: List[str] = []
    pos_keys = _get_profile_pos_keys(profile)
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
        imdbRatingCount=rec.imdbRatingCount,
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
    include_tonights_three: bool = False,
    top_rated_records: Optional[List[CatalogRecordV3]] = None,
) -> HomepageCompositionV3:
    cur_ms = now_ms or int(time.time() * 1000)
    eligible = [
        r for r in records
        if r.mediaKey not in excluded_keys and r.canonicalId not in excluded_keys
    ]
    by_popular = sorted(eligible, key=lambda r: (r.popularityScore, r.imdbRating or 0.0), reverse=True)
    by_recent = sorted(eligible, key=lambda r: (r.releaseDate, r.updatedAtMs), reverse=True)
    by_top = top_rated_records if top_rated_records is not None else rank_top_rated(eligible)

    used_keys: Set[str] = set()
    used_canonicals: Set[str] = set()
    used_titles: Set[str] = set()

    def _take_unique(pool: List[CatalogRecordV3], limit: int, *, balance_origins: bool = False) -> List[CatalogRecordV3]:
        picked: List[CatalogRecordV3] = []
        deferred: List[CatalogRecordV3] = []
        origin_counts: Counter[str] = Counter()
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
            if balance_origins:
                origin = recommendation_origin_bucket(rec.originalLanguageCode, rec.productionCountries, rec.cinemaIndustryClusters)
                if origin and origin_counts[origin] >= _MAX_UNSUPPORTED_ORIGIN_PER_RAIL:
                    deferred.append(rec)
                    continue
                if origin:
                    origin_counts[origin] += 1
            picked.append(rec)
            used_keys.add(rec.mediaKey)
            if rec.canonicalId:
                used_canonicals.add(rec.canonicalId)
            if nt:
                used_titles.add(nt)
        if deferred and len(picked) < limit:
            picked.extend(_take_unique(deferred, limit - len(picked)))
        return picked

    rails: List[HomepageRailV3] = []
    top_items = _take_unique(by_top, 10)
    pop_items = _take_unique(by_popular, 10, balance_origins=True)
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
    if include_tonights_three:
        nbw, t3, backups = _build_next_best_watch_and_tonights_picks(
            candidates=eligible,
            candidates_by_key={r.mediaKey: r for r in eligible},
            gemini_plan=None,
            profile=None,
            personalized=False,
            excluded_keys=excluded_keys,
            d1_rejected=set(),
            d1_fit_scores={},
            completed_keys=set(),
            watchlist_keys=set(),
            has_watch_evidence=False,
            verified_episode_keys=set(),
        )
    else:
        nbw, t3, backups = None, [], []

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
        nextBestWatch=nbw,
        tonightsThree=t3,
        tonightsBackups=backups,
        experimentId=_EXPERIMENT_ID,
        experimentArm="non_personalized",
        policyVersion=_POLICY_VERSION,
    )


def _hash_list(values: List[str]) -> str:
    return hashlib.sha256("|".join(values).encode("utf-8")).hexdigest()[:12]


_NON_PERS_CACHE: Dict[Tuple[str, bool, str, bool], Tuple[HomepageCompositionV3, float]] = {}
_NON_PERS_CACHE_TTL_SEC = 120.0
_NON_PERS_EMPTY_CACHE_TTL_SEC = 10.0


def _get_or_build_non_personalized_cached(
    *,
    repo: Any,
    scope_key: str,
    excluded_keys: Set[str],
    consent_active: bool,
    status: str,
    now_ms: int,
    include_tonights_three: bool = False,
) -> HomepageCompositionV3:
    now_mono = time.monotonic()
    cache_key = ("global", consent_active, status, include_tonights_three)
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
        include_tonights_three=include_tonights_three,
        top_rated_records=get_top_rated_catalog_records(repo, all_catalog, excluded_keys),
    )
    if not excluded_keys:
        if len(_NON_PERS_CACHE) >= 16:
            _NON_PERS_CACHE.clear()
        ttl = _NON_PERS_CACHE_TTL_SEC if (comp.rails or comp.nextBestWatch is not None) else _NON_PERS_EMPTY_CACHE_TTL_SEC
        _NON_PERS_CACHE[cache_key] = (comp, now_mono + ttl)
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

    include_tonights_three = (
        bool(req.includeTonightsThree)
        if req.includeTonightsThree is not None
        else bool(getattr(policy, "includeTonightsThreeInCompose", False))
    )

    consent = repo.get_consent(scope_key)
    excluded_keys: Set[str] = set(req.hiddenKeys) | set(req.mutedKeys)
    completed_keys: Set[str] = set(req.completedKeys or ())

    # Policy kill-switch gate (cloudPersonalizationConsent is unconditionally True)
    if not consent.cloudPersonalizationConsent or not policy.eiV3Enabled:
        non_pers = _get_or_build_non_personalized_cached(
            repo=repo,
            scope_key=scope_key,
            excluded_keys=excluded_keys,
            consent_active=consent.cloudPersonalizationConsent,
            status="NON_PERSONALIZED",
            now_ms=now_ms,
            include_tonights_three=include_tonights_three,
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

    if cached_snapshot is not None and not req.refresh and cached_snapshot.policyVersion == _POLICY_VERSION:
        if now_ms < cached_snapshot.expiresAtMs and not is_dirty and cached_snapshot.profileVersion == prof_ver:
            return ComposeResponseV3(
                composition=cached_snapshot.model_copy(update={"refreshStatus": "FRESH"}),
                servedFromCache=True,
                refreshTriggered=False,
            )
        if now_ms < cached_snapshot.staleUntilMs:
            needs_refresh = bool(is_dirty or now_ms >= cached_snapshot.expiresAtMs)
            triggered = _schedule_background_swr_refresh(scope_key, req) if needs_refresh else False
            return ComposeResponseV3(
                composition=cached_snapshot.model_copy(update={"refreshStatus": "STALE"}),
                servedFromCache=True,
                refreshTriggered=bool(triggered or needs_refresh),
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
            top_rated_records=get_top_rated_catalog_records(repo, all_catalog, excluded_keys),
        )
        return ComposeResponseV3(
            composition=fallback_np,
            servedFromCache=False,
            refreshTriggered=False,
            leaseActive=(lease_reason == "lease_held"),
        )

    compose_budget_sec = max(6.0, float(os.getenv("LATERBOX_EI_V3_COMPOSE_BUDGET_SEC", "20.0") or 20.0))
    compose_deadline = time.monotonic() + compose_budget_sec

    try:
        # Step 1-2: Ensure User Understanding is up to date if dirty
        if existing_profile is None or existing_profile.dirty:
            profile, _ = await synthesize_user_understanding_v3(scope_key, force_cloud=False, mode="incremental")
        else:
            profile = existing_profile

        # Step 2.5: Collect recent events for active >=3-episode series anchors and unclicked impression rotation
        recent_events = repo.list_recent_events(scope_key, limit=120)
        ep_counts_by_key: Dict[str, Set[Tuple[int, int]]] = {}
        exposed_unclicked_keys: Set[str] = {k.strip() for k in (req.recentExposedKeys or ()) if k and k.strip()}
        clicked_or_watched_recent: Set[str] = set()
        for ev in recent_events:
            tk = (ev.targetKey or "").strip()
            if not tk:
                continue
            st_upper = (ev.signalType or "").strip().upper()
            if st_upper in ("IMPRESSION", "RECOMMENDATION_IMPRESSION", "CARD_EXPOSURE"):
                exposed_unclicked_keys.add(tk)
            elif st_upper in ("OPEN", "CLICK", "DETAIL_OPEN", "WATCH_START", "WATCH_PROGRESS", "WATCH_COMPLETED", "EPISODE_COMPLETED"):
                clicked_or_watched_recent.add(tk)
            if st_upper in ("WATCH_COMPLETED", "EPISODE_COMPLETED") and ev.seasonNumber is not None and ev.episodeNumber is not None:
                ep_counts_by_key.setdefault(tk, set()).add((int(ev.seasonNumber), int(ev.episodeNumber)))
        recent_exposed_keys: Set[str] = exposed_unclicked_keys - clicked_or_watched_recent

        active_series_anchor_keys: List[str] = []
        active_series_anchor_set: Set[str] = set()
        raw_active_candidates = list(req.activeSeriesAnchorKeys or ()) + [
            tk for tk, eps in ep_counts_by_key.items() if len(eps) >= 3
        ]
        for raw_ak in raw_active_candidates:
            ak = (raw_ak or "").strip()
            if not ak or ak in excluded_keys or ak in completed_keys or ak in active_series_anchor_set:
                continue
            arec = repo.resolve_catalog_record(ak)
            # Active multi-episode anchors are strictly for TV series (never movies or partial movie clicks)
            if arec is not None and (arec.contentType or arec.format or "").lower() == "series":
                active_series_anchor_keys.append(ak)
                active_series_anchor_set.add(ak)
                if arec.mediaKey:
                    active_series_anchor_set.add(arec.mediaKey)
                if arec.canonicalId:
                    active_series_anchor_set.add(arec.canonicalId)

        # Step 3-4: Retrieve relevant + exploration catalog candidates from full SQLite scoring index
        # (or Firestore serving_pool fallback), plus dedicated per-anchor matches for completed
        # titles and active >=3-episode TV series.
        candidates, used_embeddings = await retrieve_candidates_for_user(
            profile,
            excluded_keys=excluded_keys,
            completed_keys=completed_keys,
            watchlist_keys=req.watchlistKeys,
            active_series_keys=active_series_anchor_keys,
            recent_exposed_keys=recent_exposed_keys,
            query_hints=req.recentSearchHints,
            limit=64,
            use_semantic_embeddings=policy.semanticRetrievalEnabled,
        )
        relevance_candidates = list(candidates)
        anchor_candidates_by_key: Dict[str, List[CatalogRecordV3]] = {}
        anchor_titles_by_key: Dict[str, str] = {}
        anchor_relation_by_key: Dict[str, str] = {}
        seen_cand_ids: Set[str] = {c.canonicalId or c.mediaKey for c in candidates}

        def _attach_anchor_pool(raw_keys: Sequence[str], relation: str, max_anchors: int) -> None:
            checked = 0
            for raw_k in raw_keys:
                if checked >= max_anchors:
                    break
                ck = (raw_k or "").strip()
                if not ck or ck in excluded_keys:
                    continue
                anchor_rec = repo.resolve_catalog_record(ck)
                if anchor_rec is None:
                    continue
                anchor_key = anchor_rec.mediaKey or ck
                if anchor_key in anchor_titles_by_key:
                    continue
                checked += 1
                anchor_matches = retrieve_similar_candidates_for_anchor(
                    anchor_rec,
                    profile=profile,
                    excluded_keys=excluded_keys,
                    completed_keys=completed_keys,
                    limit=28,
                    allow_unknown_stream_status=policy.allowUnknownStreamStatusInRecommendations,
                )
                if anchor_matches:
                    anchor_candidates_by_key[anchor_key] = anchor_matches
                    anchor_candidates_by_key[ck] = anchor_matches
                    if anchor_rec.canonicalId:
                        anchor_candidates_by_key[anchor_rec.canonicalId] = anchor_matches
                    anchor_titles_by_key[anchor_key] = anchor_rec.title
                    anchor_relation_by_key[anchor_key] = relation
                    for am in anchor_matches:
                        am_cid = am.canonicalId or am.mediaKey
                        if am_cid not in seen_cand_ids:
                            seen_cand_ids.add(am_cid)
                            candidates.append(am)

        if completed_keys:
            _attach_anchor_pool(list(req.completedKeys or ()), "completed", max_anchors=2)
        if active_series_anchor_keys:
            _attach_anchor_pool(active_series_anchor_keys, "active_series", max_anchors=2)

        # Dedicated full-catalog exploration pool for 'Discover Something New' (bypasses legacy 180-cap)
        exploration_candidates = retrieve_exploration_candidates_for_user(
            profile,
            excluded_keys=excluded_keys | completed_keys | set(req.watchHistoryKeys or ()),
            already_used_keys=seen_cand_ids,
            recent_exposed_keys=recent_exposed_keys,
            limit=24,
            allow_unknown_stream_status=policy.allowUnknownStreamStatusInRecommendations,
        )
        for ec in exploration_candidates:
            ec_cid = ec.canonicalId or ec.mediaKey
            if ec_cid not in seen_cand_ids:
                seen_cand_ids.add(ec_cid)
                candidates.append(ec)
        if (
            candidates
            and policy.streamVerificationEnabled
            and policy.streamVerificationMaxChecksPerCompose > 0
            and (compose_deadline - time.monotonic()) >= 4.0
        ):
            try:
                from ei.v3_ingestion import spot_verify_catalog_streams

                sv_timeout = min(4.0, max(1.0, compose_deadline - time.monotonic() - 2.0))
                sv_res = await asyncio.wait_for(
                    spot_verify_catalog_streams(
                        candidates[: max(6, policy.streamVerificationMaxChecksPerCompose * 2)],
                        max_checks=policy.streamVerificationMaxChecksPerCompose,
                    ),
                    timeout=sv_timeout,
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
            anchor_hints_payload = [
                {
                    "anchorMediaKey": ak,
                    "anchorTitle": anchor_titles_by_key.get(ak, "")[:80],
                    "anchorRelation": anchor_relation_by_key.get(ak, "completed"),
                    "recommendedRailTitle": (
                        f"Because You're Watching {anchor_titles_by_key.get(ak, '')[:64]}"
                        if anchor_relation_by_key.get(ak) == "active_series"
                        else f"Because You Watched {anchor_titles_by_key.get(ak, '')[:64]}"
                    ),
                    "similarMediaKeys": [m.mediaKey for m in anchor_candidates_by_key[ak][:10]],
                }
                for ak in anchor_titles_by_key
            ]
            prompt_payload = json.dumps(
                {
                    "SURFACE": req.surfaceKey,
                    "USER_UNDERSTANDING": compact_profile,
                    "RECENT_WATCH_HISTORY_KEYS": req.watchHistoryKeys[:20],
                    **(
                        {"ANCHOR_SIMILAR_CANDIDATES": anchor_hints_payload}
                        if anchor_hints_payload
                        else {}
                    ),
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
            tonights_three_inst = (
                " and in the same pass pick one nextBestWatchKey (+ short grounded nextBestWatchReason), "
                "up to 3 diverse tonightsThreeKeys (+ matching tonightsThreeReasons), and up to 3 distinct tonightsBackupKeys "
                "(+ matching tonightsBackupReasons). Output a JSON object with keys: rails (array of {id, title, strategy, "
                "reasoning, anchorMediaKey, mediaKeys}), surpriseMediaKey, surpriseReason, nextBestWatchKey, "
                "nextBestWatchReason, tonightsThreeKeys, tonightsThreeReasons, tonightsBackupKeys, tonightsBackupReasons."
                if include_tonights_three
                else ". Output a JSON object with keys: rails (array of {id, title, strategy, reasoning, anchorMediaKey, "
                "mediaKeys}), surpriseMediaKey, surpriseReason."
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
                "theme, genre, or verified regional attributes (never fabricate watch history or unsupported facts), pick one unexpected "
                "surpriseMediaKey"
                + tonights_three_inst
            )
            schema_model = _GeminiHomepagePlan if include_tonights_three else _GeminiHomepagePlanCore
            try:
                comp_cache_key = gw.make_cache_key(
                    "compose_v3",
                    {
                        "scope": scope_key,
                        "surface": req.surfaceKey,
                        "pver": profile.profileVersion,
                        "policy": _POLICY_VERSION,
                        "sess": profile.sessionIntent.classification,
                        "histHash": _hash_list(req.watchHistoryKeys[:50]),
                        "exclHash": _hash_list(sorted(excluded_keys)[:50]),
                        "compHash": _hash_list(sorted(completed_keys)[:50]),
                        "actHash": _hash_list(sorted(active_series_anchor_keys)[:16]),
                        "expHash": _hash_list(sorted(recent_exposed_keys)[:30]),
                        "searchHash": _hash_list(req.recentSearchHints[:8]),
                        "regHash": _hash_list(
                            sorted([*orig_lang_summary.keys(), *industry_summary.keys()])
                        ),
                        "refresh": req.refresh,
                        "t3": include_tonights_three,
                        "cands": [c.mediaKey for c in candidates[:20]],
                    },
                )
                gen_res = await gw.generate_structured(
                    options=GatewayRequestOptions(
                        task="homepage_composition",
                        priority=TaskPriority.USER_UNDERSTANDING,
                        enforceWallClockDeadline=True,
                        cacheKey=comp_cache_key,
                        cacheTtlSec=min(300.0, float(policy.homepageCompositionTtlSec)),
                    ),
                    system_instruction=system_inst,
                    contents=[{"role": "user", "parts": [{"text": prompt_payload}]}],
                    response_schema_model=schema_model,
                    temperature=0.25,
                    max_output_tokens=2800 if include_tonights_three else 2200,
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
        watchlist_keys_set: Set[str] = set(req.watchlistKeys or ())
        has_watch_evidence = bool(req.watchHistoryKeys or completed_keys)
        verified_ep_keys: Set[str] = {
            ev.targetKey
            for ev in recent_events
            if ev.targetKey and ev.signalType.strip().upper() in ("EPISODE_RELEASED", "NEW_EPISODE_VERIFIED")
        }
        profile_has_signals = bool(
            any(v > 0.1 for v in (profile.longTermInterests or {}).values())
            or any(v > 0.1 for v in (profile.recentInterests or {}).values())
            or any(v > 0.1 for k, v in (profile.explicitPreferences or {}).items() if not k.startswith("title:"))
            or any(v > 0.1 for v in (profile.inferredPreferences or {}).values())
            or any(v > 0.1 for v in (profile.creatorAffinities or {}).values())
            or any(v > 0.1 for v in (profile.franchiseAffinities or {}).values())
            or any(e.weight > 0.1 for e in (profile.originalLanguagePreferences or {}).values())
            or any(e.weight > 0.1 for e in (profile.productionCountryPreferences or {}).values())
            or any(e.weight > 0.1 for e in (profile.cinemaIndustryPreferences or {}).values())
            or bool(req.recentSearchHints)
            or bool(profile.sessionIntent.recentQueries)
        )

        # Original language is independent of audio tracks. In broad rails, popularity
        # and a model's choices can otherwise consume all slots from one market.
        prefers_origin = recommendation_origin_preference(
            profile, (*req.recentSearchHints, *profile.sessionIntent.recentQueries),
        )

        def unsupported_origin(item: CatalogRecordV3 | HomepageRailItemV3) -> str:
            if prefers_origin(item.originalLanguageCode, item.productionCountries, item.cinemaIndustryClusters):
                return ""
            return recommendation_origin_bucket(item.originalLanguageCode, item.productionCountries, item.cinemaIndustryClusters)

        validated_rails: List[HomepageRailV3] = []
        used_item_keys: Set[str] = set()
        used_canonicals_early: Set[str] = set()
        used_titles_early: Set[str] = set()
        top_keys_for_validation: List[str] = []

        if gemini_plan is not None and gemini_plan.rails:
            for rplan in gemini_plan.rails:
                valid_items: List[HomepageRailItemV3] = []
                strat = rplan.strategy if rplan.strategy in _ALLOWED_STRATEGIES else "picked_for_you"
                origin_counts: Counter[str] = Counter()
                rec_id = f"rec_{_sanitize_id(rplan.id)}_{uuid.uuid4().hex[:8]}"
                rail_keys_added: Set[str] = set()
                rail_canonicals_added: Set[str] = set()
                rail_titles_added: Set[str] = set()
                for mk in rplan.mediaKeys:
                    cand = candidates_by_key.get(mk)
                    if cand is None or mk in excluded_keys or mk in used_item_keys or mk in rail_keys_added:
                        continue
                    if rplan.strategy == "picked_for_you" and is_cam_or_low_quality_title(cand.title):
                        continue
                    nt = _norm_title_key(cand.title)
                    if (
                        cand.mediaKey in used_item_keys
                        or cand.mediaKey in rail_keys_added
                        or (cand.canonicalId and (cand.canonicalId in used_canonicals_early or cand.canonicalId in rail_canonicals_added))
                        or (nt and (nt in used_titles_early or nt in rail_titles_added))
                    ):
                        continue
                    origin = unsupported_origin(cand) if strat in _ORIGIN_DIVERSITY_STRATEGIES else ""
                    if origin and origin_counts[origin] >= _MAX_UNSUPPORTED_ORIGIN_PER_RAIL:
                        continue
                    if origin:
                        origin_counts[origin] += 1
                    item_reason, _ = _validate_or_fallback_reason(
                        rplan.reasoning,
                        cand,
                        profile=profile,
                        personalized=True,
                        completed_keys=completed_keys,
                        watchlist_keys=watchlist_keys_set,
                        has_watch_evidence=has_watch_evidence,
                        verified_episode_keys=verified_ep_keys,
                    )
                    valid_items.append(
                        _to_rail_item(
                            cand,
                            recommendation_id=rec_id,
                            confidence=0.82,
                            reason=item_reason,
                            matched_dimensions=_matched_dimensions_for_record(cand, profile),
                        )
                    )
                    rail_keys_added.add(mk)
                    rail_keys_added.add(cand.mediaKey)
                    if cand.canonicalId:
                        rail_canonicals_added.add(cand.canonicalId)
                    if nt:
                        rail_titles_added.add(nt)
                    if len(valid_items) >= 10:
                        break
                if valid_items:
                    title_low = (rplan.title or "").strip().lower()
                    is_byw_rail = (
                        strat == "because_you_enjoyed"
                        or rplan.strategy == "because_you_watched"
                        or title_low.startswith("because you watched")
                        or title_low.startswith("because you're watching")
                        or title_low.startswith("because you\u2019re watching")
                        or title_low.startswith("because you enjoyed")
                    )
                    resolved_anchor_key: Optional[str] = None
                    final_rail_title = rplan.title[:120]
                    if is_byw_rail:
                        strat = "because_you_enjoyed"
                        eligible_completed_base = [ck for ck in completed_keys if ck not in excluded_keys]
                        eligible_completed: Set[str] = set(eligible_completed_base)
                        if eligible_completed_base:
                            if hasattr(repo, "resolve_canonical_ids_cached"):
                                eligible_completed.update(repo.resolve_canonical_ids_cached(eligible_completed_base))
                            else:
                                for ck in eligible_completed_base:
                                    crec = repo.resolve_catalog_record(ck)
                                    if crec is not None:
                                        eligible_completed.add(crec.mediaKey)
                                        if crec.canonicalId:
                                            eligible_completed.add(crec.canonicalId)
                        eligible_active: Set[str] = set(active_series_anchor_set)
                        raw_anchor = (rplan.anchorMediaKey or "").strip()
                        if raw_anchor:
                            arec = repo.resolve_catalog_record(raw_anchor)
                            matches_completed = (
                                raw_anchor in eligible_completed
                                or (arec is not None and (arec.mediaKey in eligible_completed or (arec.canonicalId and arec.canonicalId in eligible_completed)))
                            )
                            matches_active = (
                                raw_anchor in eligible_active
                                or (arec is not None and (arec.mediaKey in eligible_active or (arec.canonicalId and arec.canonicalId in eligible_active)))
                            )
                            if not (matches_completed or matches_active):
                                continue
                            # Resolve anchor key to the actual key present in anchor_candidates_by_key
                            # (preferring arec.mediaKey when raw_anchor is an alias). Skip anchored BYW rail
                            # when dedicated_matches is empty/missing instead of letting arbitrary Gemini items through.
                            if (
                                arec is not None
                                and arec.mediaKey in anchor_candidates_by_key
                                and anchor_candidates_by_key[arec.mediaKey]
                            ):
                                resolved_anchor_key = arec.mediaKey
                                dedicated_matches = anchor_candidates_by_key[arec.mediaKey]
                            elif (
                                raw_anchor in anchor_candidates_by_key
                                and anchor_candidates_by_key[raw_anchor]
                            ):
                                resolved_anchor_key = raw_anchor
                                dedicated_matches = anchor_candidates_by_key[raw_anchor]
                            elif (
                                arec is not None
                                and arec.canonicalId
                                and arec.canonicalId in anchor_candidates_by_key
                                and anchor_candidates_by_key[arec.canonicalId]
                            ):
                                resolved_anchor_key = arec.canonicalId
                                dedicated_matches = anchor_candidates_by_key[arec.canonicalId]
                            else:
                                continue
                            anchor_display_title = (
                                anchor_titles_by_key.get(resolved_anchor_key)
                                or anchor_titles_by_key.get(raw_anchor)
                                or (arec.title if arec is not None and arec.title else "")
                            )
                            if anchor_display_title:
                                if matches_active and not matches_completed:
                                    final_rail_title = f"Because You're Watching {anchor_display_title}"[:120]
                                else:
                                    final_rail_title = f"Because You Watched {anchor_display_title}"[:120]
                            allowed_anchor_keys = {
                                k for m in dedicated_matches for k in (m.mediaKey, m.canonicalId) if k
                            }
                            valid_items = [
                                it for it in valid_items
                                if it.mediaKey in allowed_anchor_keys
                                or (candidates_by_key.get(it.mediaKey) and candidates_by_key[it.mediaKey].canonicalId in allowed_anchor_keys)
                            ]
                            if not valid_items:
                                continue
                        elif anchor_titles_by_key:
                            # Infer anchor ONLY when title (after stripping BYW prefix) unambiguously matches an
                            # anchor's exact normalized title, or items strongly overlap one pool;
                            # never allow substring collisions ("You", "It", "Her", "Us") or blind fallback.
                            inferred_anchor: Optional[str] = None
                            stripped_byw_title = re.sub(
                                r"^\s*because\s+you(?:['\u2019]re|\s+are|re)?\s+(?:watch(?:ed|ing)|enjoy(?:ed|ing)|liked?)\s+",
                                "",
                                title_low,
                            ).strip()
                            stripped_byw_norm = _norm_title_key(stripped_byw_title)
                            if stripped_byw_norm:
                                exact_matches = [
                                    ak for ak, atitle in anchor_titles_by_key.items()
                                    if atitle and _norm_title_key(atitle) == stripped_byw_norm
                                ]
                                if len(exact_matches) == 1:
                                    inferred_anchor = exact_matches[0]
                            if inferred_anchor is None:
                                best_ak: Optional[str] = None
                                best_overlap = 0
                                best_tied = False
                                item_keys_set: Set[str] = set()
                                for it in valid_items:
                                    item_keys_set.add(it.mediaKey)
                                    crec = candidates_by_key.get(it.mediaKey)
                                    if crec is not None and crec.canonicalId:
                                        item_keys_set.add(crec.canonicalId)
                                for ak, matches in anchor_candidates_by_key.items():
                                    if ak not in anchor_titles_by_key:
                                        continue
                                    match_keys = {
                                        k for m in matches for k in (m.mediaKey, m.canonicalId) if k
                                    }
                                    overlap = sum(
                                        1 for it in valid_items
                                        if it.mediaKey in match_keys
                                        or (
                                            candidates_by_key.get(it.mediaKey) is not None
                                            and candidates_by_key[it.mediaKey].canonicalId in match_keys
                                        )
                                    )
                                    if overlap > best_overlap:
                                        best_overlap = overlap
                                        best_ak = ak
                                        best_tied = False
                                    elif overlap > 0 and overlap == best_overlap:
                                        best_tied = True
                                if (
                                    best_ak is not None
                                    and not best_tied
                                    and best_overlap >= max(1, len(valid_items) // 2 + (len(valid_items) % 2))
                                ):
                                    inferred_anchor = best_ak
                            if inferred_anchor is None:
                                continue
                            dedicated_matches = anchor_candidates_by_key.get(inferred_anchor)
                            if not dedicated_matches:
                                continue
                            resolved_anchor_key = inferred_anchor
                            anchor_title = anchor_titles_by_key[resolved_anchor_key]
                            if anchor_relation_by_key[resolved_anchor_key] == "active_series":
                                final_rail_title = f"Because You're Watching {anchor_title}"[:120]
                            else:
                                final_rail_title = f"Because You Watched {anchor_title}"[:120]
                            allowed_anchor_keys = {
                                k for m in dedicated_matches for k in (m.mediaKey, m.canonicalId) if k
                            }
                            valid_items = [
                                it for it in valid_items
                                if it.mediaKey in allowed_anchor_keys
                                or (candidates_by_key.get(it.mediaKey) and candidates_by_key[it.mediaKey].canonicalId in allowed_anchor_keys)
                            ]
                            if not valid_items:
                                continue
                        else:
                            continue
                    else:
                        resolved_anchor_key = rplan.anchorMediaKey if rplan.anchorMediaKey in candidates_by_key else None
                    for it in valid_items:
                        used_item_keys.add(it.mediaKey)
                        cand_surv = candidates_by_key.get(it.mediaKey)
                        if cand_surv is not None:
                            used_item_keys.add(cand_surv.mediaKey)
                            if cand_surv.canonicalId:
                                used_canonicals_early.add(cand_surv.canonicalId)
                            nt_surv = _norm_title_key(cand_surv.title)
                            if nt_surv:
                                used_titles_early.add(nt_surv)
                        if len(top_keys_for_validation) < 8:
                            top_keys_for_validation.append(it.mediaKey)
                    rail_reasoning_clean = (rplan.reasoning or "").strip()
                    if rail_reasoning_clean and valid_items:
                        rail_rec_for_check = candidates_by_key.get(valid_items[0].mediaKey)
                        if rail_rec_for_check is not None:
                            rail_reasoning_clean, _ = _validate_or_fallback_reason(
                                rail_reasoning_clean,
                                rail_rec_for_check,
                                profile=profile,
                                personalized=True,
                                completed_keys=completed_keys,
                                watchlist_keys=watchlist_keys_set,
                                has_watch_evidence=has_watch_evidence,
                                verified_episode_keys=verified_ep_keys,
                            )
                    validated_rails.append(
                        HomepageRailV3(
                            id=_sanitize_id(rplan.id) or f"rail_{len(validated_rails) + 1}",
                            title=final_rail_title,
                            strategy=strat,
                            priority=(len(validated_rails) + 1) * 10,
                            maxItems=10,
                            recommendationId=rec_id,
                            reasoning=rail_reasoning_clean[:280],
                            anchorMediaKey=resolved_anchor_key,
                            items=valid_items,
                        )
                    )

        # Decision 1 safety & fit validation on top selected titles when cloud composition ran
        if validated_rails and top_keys_for_validation and not policy.globalPaused and (compose_deadline - time.monotonic()) >= 2.5:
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
                        priority=TaskPriority.USER_UNDERSTANDING,
                        cacheKey=d1_cache_key,
                        cacheTtlSec=180.0,
                        enforceWallClockDeadline=True,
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

        # Seed missing strategies before filling existing rails to their display size.
        # Only commit a new rail when it can supply four distinct, eligible titles.
        if gemini_plan is not None:
            strategy_names = {
                "picked_for_you": "Picked for You",
                "because_you_enjoyed": "Because You Enjoyed",
                "discover_something_new": "Discover Something New",
                "trending_in_interests": "Trending in Your Interests",
            }
            existing_strategies = {rail.strategy for rail in validated_rails}
            missing = set(strategy_names) - existing_strategies
            if len(validated_rails) + len(missing) > 6:
                optional_slots = max(0, 6 - len(strategy_names))
                prioritized = []
                for rail in validated_rails:
                    if rail.strategy in strategy_names:
                        prioritized.append(rail)
                    elif optional_slots > 0:
                        prioritized.append(rail)
                        optional_slots -= 1
                validated_rails = prioritized[:6]
                used_item_keys = {item.mediaKey for rail in validated_rails for item in rail.items}
                used_titles = {_norm_title_key(item.title) for rail in validated_rails for item in rail.items}
                used_canonicals = {
                    rec.canonicalId for key in used_item_keys
                    if (rec := candidates_by_key.get(key)) is not None and rec.canonicalId
                }

            eligible = {
                rec.mediaKey: rec for rec in candidates
                if rec.mediaKey not in d1_rejected
                and rec.mediaKey not in watch_avoid and rec.canonicalId not in watch_avoid
                and rec.mediaKey not in excluded_keys and rec.canonicalId not in excluded_keys
                and is_record_eligible_for_recommendation(
                    rec, exclude_cam=True,
                    allow_unknown_stream_status=policy.allowUnknownStreamStatusInRecommendations,
                )[0]
            }
            # Retain enough candidates to bring the model's sparse rails up to display size.
            needed = sum(max(0, 8 - len(rail.items)) for rail in validated_rails)
            spare = len({
                _norm_title_key(rec.title) for rec in eligible.values()
                if rec.mediaKey not in used_item_keys and rec.canonicalId not in used_canonicals
                and _norm_title_key(rec.title) not in used_titles
            }) - needed

            # Keep eligible cards from underrepresented origins available to
            # sparse model rails that already hit their unsupported-origin cap.
            reserved_for_model: Set[str] = set()
            for rail in validated_rails:
                if rail.strategy not in _ORIGIN_DIVERSITY_STRATEGIES or len(rail.items) >= 8:
                    continue
                count_by_origin = Counter(unsupported_origin(item) for item in rail.items)
                slots = 8 - len(rail.items)
                for rec in relevance_candidates:
                    if rec.mediaKey not in eligible or rec.mediaKey in used_item_keys or rec.mediaKey in reserved_for_model:
                        continue
                    origin = unsupported_origin(rec)
                    if origin and count_by_origin[origin] >= _MAX_UNSUPPORTED_ORIGIN_PER_RAIL:
                        continue
                    reserved_for_model.add(rec.mediaKey)
                    count_by_origin[origin] += 1
                    slots -= 1
                    if slots == 0:
                        break

            def seed_rail(strategy: str, pool: List[CatalogRecordV3], anchor_key: Optional[str] = None) -> None:
                nonlocal spare
                if strategy not in missing or spare < 4 or len(validated_rails) >= 6:
                    return
                anchor_title = anchor_titles_by_key.get(anchor_key or "")
                active_anchor = anchor_relation_by_key.get(anchor_key or "") == "active_series"
                title = strategy_names[strategy]
                if anchor_title:
                    prefix = "Because You're Watching" if active_anchor else title
                    title = f"{prefix} {anchor_title}"
                rid = f"rec_{strategy}_{uuid.uuid4().hex[:8]}"
                selected = []
                keys: Set[str] = set()
                canonicals: Set[str] = set()
                titles: Set[str] = set()
                origins: Counter[str] = Counter()
                for candidate in pool:
                    rec = eligible.get(candidate.mediaKey)
                    if rec is None:
                        continue
                    nt = _norm_title_key(rec.title)
                    if (
                        rec.mediaKey in used_item_keys or rec.mediaKey in keys
                        or (not anchor_key and rec.mediaKey in reserved_for_model)
                        or (rec.canonicalId and (rec.canonicalId in used_canonicals or rec.canonicalId in canonicals))
                        or nt in used_titles or nt in titles
                    ):
                        continue
                    origin = unsupported_origin(rec) if strategy in _ORIGIN_DIVERSITY_STRATEGIES else ""
                    if origin and origins[origin] >= _MAX_UNSUPPORTED_ORIGIN_PER_RAIL:
                        continue
                    if origin:
                        origins[origin] += 1
                    reason, _ = _deterministic_evidence_reason(
                        rec, profile=profile, personalized=True,
                        watchlist_keys=watchlist_keys_set, has_new_episode=rec.mediaKey in verified_ep_keys,
                    )
                    selected.append(_to_rail_item(
                        rec, recommendation_id=rid, confidence=0.72,
                        reason=f"Similar to {anchor_title[:60]}." if anchor_title else reason,
                        matched_dimensions=_matched_dimensions_for_record(rec, profile),
                    ))
                    keys.add(rec.mediaKey)
                    if rec.canonicalId:
                        canonicals.add(rec.canonicalId)
                    titles.add(nt)
                    if len(selected) == 4:
                        break
                if len(selected) < 4:
                    return
                used_item_keys.update(keys)
                used_canonicals.update(canonicals)
                used_titles.update(titles)
                missing.remove(strategy)
                spare -= len(selected)
                validated_rails.append(HomepageRailV3(
                    id=strategy, title=title[:120], strategy=strategy,
                    priority=(len(validated_rails) + 1) * 10, maxItems=10,
                    recommendationId=rid, anchorMediaKey=anchor_key, items=selected,
                ))

            for anchor_key in anchor_titles_by_key:
                seed_rail("because_you_enjoyed", anchor_candidates_by_key[anchor_key], anchor_key)
            seed_rail("picked_for_you", relevance_candidates)
            if profile_has_signals and "trending_in_interests" in missing:
                trending = [
                    rec for rec in relevance_candidates
                    if _matched_dimensions_for_record(rec, profile)
                ]
                trending.sort(key=lambda rec: (rec.popularityScore, rec.mediaKey), reverse=True)
                seed_rail("trending_in_interests", trending)
            seed_rail("discover_something_new", exploration_candidates + relevance_candidates)

        if validated_rails:
            fallback_catalog: Optional[List[CatalogRecordV3]] = None
            strict_unwatched_strategies = {
                "picked_for_you",
                "discover_something_new",
                "explore_different_genre",
                "because_you_enjoyed",
                "trending_in_interests",
            }
            exploration_strategies = {
                "discover_something_new",
                "explore_different_genre",
                "hidden_gems",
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

                rail_seen_keys: Set[str] = {it.mediaKey for it in rail.items}
                rail_rec_id = rail.recommendationId or f"rec_{_sanitize_id(rail.id)}_{uuid.uuid4().hex[:8]}"
                is_exploration_rail = rail.strategy in exploration_strategies
                disallow_cam = rail.strategy == "picked_for_you" or is_exploration_rail
                balance_origins = rail.strategy in _ORIGIN_DIVERSITY_STRATEGIES
                origin_counts = Counter(
                    origin for item in rail.items if balance_origins and (origin := unsupported_origin(item))
                )

                def _affinity_score(cand: CatalogRecordV3) -> float:
                    dims = _matched_dimensions_for_record(cand, profile)
                    score = float(len(dims)) * 1.25
                    if cand.mediaKey in watchlist_keys_set or (cand.canonicalId and cand.canonicalId in watchlist_keys_set):
                        score += 1.5
                    if cand.mediaKey in d1_fit_scores:
                        score += float(d1_fit_scores[cand.mediaKey])
                    if req.recentSearchHints:
                        hay = f"{cand.title} {' '.join(cand.genres)} {' '.join(cand.themes)}".lower()
                        for hint in req.recentSearchHints:
                            h = (hint or "").strip().lower()
                            if h and h in hay:
                                score += 1.0
                    return score

                reserve_origin_counts: Counter[str] = Counter()

                def _try_append_pool(
                    pool: List[CatalogRecordV3],
                    allow_watched: bool,
                    *,
                    target_list: List[HomepageRailItemV3],
                    target_cap: int,
                    mark_global: bool = True,
                    allow_zero_affinity: bool = False,
                    relax_origin_cap: bool = False,
                ) -> None:
                    counts = origin_counts if mark_global else reserve_origin_counts
                    origin_cap = _MAX_UNSUPPORTED_ORIGIN_PER_RAIL if mark_global else 3
                    ranked_pool = sorted(
                        pool,
                        key=lambda r: (
                            _affinity_score(r),
                            min(0.45, math.log1p(max(0.0, float(r.popularityScore or 0.0))) / 8.0),
                            float(r.imdbRating or 0.0),
                        ),
                        reverse=True,
                    )
                    for cand in ranked_pool:
                        if len(target_list) >= target_cap:
                            break
                        mk = cand.mediaKey
                        nt = _norm_title_key(cand.title)
                        if not is_record_eligible_for_recommendation(
                            cand, exclude_cam=disallow_cam,
                            allow_unknown_stream_status=policy.allowUnknownStreamStatusInRecommendations,
                        )[0]:
                            continue
                        if (
                            not mk
                            or mk in excluded_keys
                            or (cand.canonicalId and cand.canonicalId in excluded_keys)
                            or mk in d1_rejected
                            or mk in rail_seen_keys
                            or mk in used_item_keys
                            or (cand.canonicalId and cand.canonicalId in used_canonicals)
                            or (nt and nt in used_titles)
                        ):
                            continue
                        if not allow_watched and (mk in watch_avoid or (cand.canonicalId and cand.canonicalId in watch_avoid)):
                            continue
                        aff = _affinity_score(cand)
                        if profile_has_signals and not allow_zero_affinity and aff <= 0.0:
                            continue
                        origin = unsupported_origin(cand) if balance_origins else ""
                        if origin and counts[origin] >= origin_cap and not relax_origin_cap:
                            continue
                        if origin:
                            counts[origin] += 1
                        conf = 0.72
                        if mk in d1_fit_scores:
                            conf = round((conf + d1_fit_scores[mk]) / 2.0, 3)
                        bf_reason, _ = _validate_or_fallback_reason(
                            rail.reasoning or "Matched to your discovery profile.",
                            cand,
                            profile=profile,
                            personalized=True,
                            completed_keys=completed_keys,
                            watchlist_keys=watchlist_keys_set,
                            has_watch_evidence=has_watch_evidence,
                            verified_episode_keys=verified_ep_keys,
                        )
                        target_list.append(
                            _to_rail_item(
                                cand,
                                recommendation_id=rail_rec_id,
                                confidence=conf,
                                reason=bf_reason,
                                matched_dimensions=_matched_dimensions_for_record(cand, profile),
                            )
                        )
                        rail_seen_keys.add(mk)
                        if mark_global:
                            used_item_keys.add(mk)
                            if cand.canonicalId:
                                used_canonicals.add(cand.canonicalId)
                            if nt:
                                used_titles.add(nt)

                if len(rail.items) < 8:
                    is_anchored_byw = bool(rail.strategy == "because_you_enjoyed" and rail.anchorMediaKey)
                    if is_anchored_byw:
                        dedicated_pool = anchor_candidates_by_key.get(rail.anchorMediaKey)
                        if dedicated_pool:
                            _try_append_pool(
                                dedicated_pool,
                                allow_watched=False,
                                target_list=rail.items,
                                target_cap=8,
                                allow_zero_affinity=True,
                            )
                    if not is_anchored_byw:
                        if is_exploration_rail and exploration_candidates:
                            _try_append_pool(
                                exploration_candidates,
                                allow_watched=False,
                                target_list=rail.items,
                                target_cap=8,
                                allow_zero_affinity=True,
                            )
                        _try_append_pool(candidates, allow_watched=False, target_list=rail.items, target_cap=8)
                        if len(rail.items) < 8 and rail.strategy not in strict_unwatched_strategies:
                            _try_append_pool(candidates, allow_watched=True, target_list=rail.items, target_cap=8)
                        if len(rail.items) < 8:
                            if fallback_catalog is None:
                                fallback_catalog = retrieve_exploration_candidates_for_user(
                                    profile,
                                    excluded_keys=excluded_keys,
                                    already_used_keys=used_item_keys | used_canonicals,
                                    recent_exposed_keys=recent_exposed_keys,
                                    limit=32,
                                    allow_unknown_stream_status=policy.allowUnknownStreamStatusInRecommendations,
                                )
                                if not fallback_catalog:
                                    eligible_extra: List[CatalogRecordV3] = []
                                    for rec in repo.get_catalog_serving_pool(include_unavailable=False):
                                        ok_elig, _ = is_record_eligible_for_recommendation(
                                            rec,
                                            allow_unknown_stream_status=policy.allowUnknownStreamStatusInRecommendations,
                                        )
                                        if ok_elig:
                                            eligible_extra.append(rec)
                                    fallback_catalog = eligible_extra
                            _try_append_pool(
                                fallback_catalog,
                                allow_watched=False,
                                target_list=rail.items,
                                target_cap=8,
                                allow_zero_affinity=is_exploration_rail,
                            )
                            if len(rail.items) < 8 and rail.strategy not in strict_unwatched_strategies:
                                _try_append_pool(
                                    fallback_catalog,
                                    allow_watched=True,
                                    target_list=rail.items,
                                    target_cap=8,
                                    allow_zero_affinity=is_exploration_rail,
                                )

                if balance_origins and len(rail.items) < 8 and not (rail.strategy == "because_you_enjoyed" and rail.anchorMediaKey):
                    _try_append_pool(
                        candidates + (fallback_catalog or []),
                        allow_watched=False,
                        target_list=rail.items,
                        target_cap=8,
                        allow_zero_affinity=is_exploration_rail,
                        relax_origin_cap=True,
                    )

                # Populate up to 6 reserve items per rail so client dedup against Hero/Watchlist/Continue Watching
                # can seamlessly replenish rails back to 8-10 cards without leaving 1-card orphan rails.
                reserve_list: List[HomepageRailItemV3] = []
                if rail.strategy == "because_you_enjoyed" and rail.anchorMediaKey:
                    dedicated_pool = anchor_candidates_by_key.get(rail.anchorMediaKey)
                    if dedicated_pool:
                        _try_append_pool(
                            dedicated_pool,
                            allow_watched=False,
                            target_list=reserve_list,
                            target_cap=6,
                            mark_global=False,
                            allow_zero_affinity=True,
                        )
                else:
                    if is_exploration_rail and exploration_candidates:
                        _try_append_pool(
                            exploration_candidates,
                            allow_watched=False,
                            target_list=reserve_list,
                            target_cap=6,
                            mark_global=False,
                            allow_zero_affinity=True,
                        )
                    if len(reserve_list) < 6:
                        _try_append_pool(
                            candidates,
                            allow_watched=False,
                            target_list=reserve_list,
                            target_cap=6,
                            mark_global=False,
                            allow_zero_affinity=is_exploration_rail,
                        )
                    if balance_origins and len(reserve_list) < 6:
                        _try_append_pool(
                            candidates,
                            allow_watched=False,
                            target_list=reserve_list,
                            target_cap=6,
                            mark_global=False,
                            allow_zero_affinity=is_exploration_rail,
                            relax_origin_cap=True,
                        )
                rail.reserveItems = reserve_list[:6]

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
                top_rated_records=get_top_rated_catalog_records(repo, None, excluded_keys),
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
                surprise_reason, _ = _validate_or_fallback_reason(
                    gemini_plan.surpriseReason or "Picked as an exploratory discovery beyond your usual queue.",
                    s_cand,
                    profile=profile,
                    personalized=True,
                    completed_keys=completed_keys,
                    watchlist_keys=watchlist_keys_set,
                    has_watch_evidence=has_watch_evidence,
                    verified_episode_keys=verified_ep_keys,
                )
                surprise_item = _to_rail_item(
                    s_cand,
                    recommendation_id=f"rec_surprise_{uuid.uuid4().hex[:8]}",
                    confidence=0.78,
                    reason=surprise_reason,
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
            if is_cam_or_low_quality_title(cand.title):
                continue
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
            raw_hero_reason = (
                f"For you — matches your {', '.join(human_dims[:2])} taste."
                if human_dims
                else "Picked for you based on your viewing taste."
            )
            hero_reason, _ = _validate_or_fallback_reason(
                raw_hero_reason,
                cand,
                profile=profile,
                personalized=True,
                completed_keys=completed_keys,
                watchlist_keys=watchlist_keys_set,
                has_watch_evidence=has_watch_evidence,
                verified_episode_keys=verified_ep_keys,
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

        if include_tonights_three:
            nbw_decision, tonights_three, tonights_backups = _build_next_best_watch_and_tonights_picks(
                candidates=candidates,
                candidates_by_key=candidates_by_key,
                gemini_plan=gemini_plan,
                profile=profile,
                personalized=True,
                excluded_keys=excluded_keys,
                d1_rejected=d1_rejected,
                d1_fit_scores=d1_fit_scores,
                completed_keys=completed_keys,
                watchlist_keys=watchlist_keys_set,
                has_watch_evidence=has_watch_evidence,
                verified_episode_keys=verified_ep_keys,
            )
        else:
            nbw_decision, tonights_three, tonights_backups = None, [], []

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
            nextBestWatch=nbw_decision,
            tonightsThree=tonights_three,
            tonightsBackups=tonights_backups,
            experimentId=_EXPERIMENT_ID,
            experimentArm="personalized_v1",
            policyVersion=_POLICY_VERSION,
        )
        saved = repo.save_snapshot(scope_key, composition)
        return ComposeResponseV3(composition=saved, servedFromCache=False, refreshTriggered=True)
    finally:
        repo.release_refresh_lease(scope_key, lease_owner)


def _sanitize_id(raw: str) -> str:
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in (raw or "").strip().lower()).strip("_")[:64]
