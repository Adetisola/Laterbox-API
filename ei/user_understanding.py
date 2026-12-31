"""Hybrid Cloud User Understanding Engine with deterministic continuity and explicit feedback authority."""

from __future__ import annotations

import json
import logging
import math
import time
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from ei.models import (
    CloudUserProfile,
    EiSignalEvent,
    ExplicitTitleFeedbackRecord,
    FacetType,
    UserFacetRecord,
)
from ei.repository import get_ei_repository
from gateway import GatewayError, GatewayRequestOptions, TaskPriority, get_model_gateway

logger = logging.getLogger("laterbox_ei.understanding")

_BEHAVIORAL_POSITIVE_SIGNALS = {
    "TITLE_LIKE": 1.4,
    "WATCH_COMPLETED": 1.35,
    "REWATCH": 1.5,
    "MANUAL_WATCHED": 0.9,
    "WATCHLIST_ADD": 0.85,
    "REMINDER_SET": 0.85,
    "MOVIE_DOWNLOAD": 0.95,
    "TITLE_SHARE": 1.0,
    "COLLECTION_ADD": 0.9,
    "WATCH_PROGRESS": 0.65,
    "PLAYBACK_START": 0.35,
    "DETAIL_OPEN": 0.25,
    "LINK_SAVE": 0.6,
    "LINK_READ": 0.65,
    "RESURFACE_OPENED": 0.45,
    "NOTIFICATION_OPENED": 0.45,
}
_BEHAVIORAL_NEGATIVE_SIGNALS = {
    "TITLE_DISLIKE": 1.4,
    "MOVIE_HIDE": 1.1,
    "SERIES_MUTE": 1.0,
    "CONTINUE_WATCHING_REMOVE": 0.55,
    "EARLY_PLAYBACK_EXIT": 0.40,
}
_WEAK_INTENT_SIGNALS = {"SEARCH_QUERY": 0.28}

_SEARCH_ONLY_SCORE_CAP = 0.48
_SEARCH_ONLY_CONFIDENCE_CAP = 0.42
_MS_PER_DAY = 86_400_000.0


def _half_life_for_facet_type(ft: FacetType) -> float:
    if ft in ("EXPLICIT_LIKE", "EXPLICIT_DISLIKE"):
        return 365.0
    if ft == "SHORT_TERM_INTENT":
        return 7.0
    if ft == "ACTIVE_GOAL":
        return 14.0
    if ft in ("ENDURING_INTEREST", "TONAL_PREFERENCE", "NARRATIVE_PREFERENCE", "CHARACTER_PREFERENCE", "PACING_PREFERENCE"):
        return 30.0
    return 21.0


def _normalize_topic(raw: str) -> str:
    return (raw or "").strip().lower()[:80]


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _ensure_authoritative_explicit_facets(profile: CloudUserProfile) -> CloudUserProfile:
    """Enforces that explicit LIKE/DISLIKE title feedback and facets are never overwritten by inference."""
    feedback_by_key: Dict[str, ExplicitTitleFeedbackRecord] = {}
    for fb in sorted(profile.explicitTitleFeedback, key=lambda f: f.updatedAtMs):
        existing = feedback_by_key.get(fb.mediaKey)
        if existing is None or fb.updatedAtMs >= existing.updatedAtMs:
            feedback_by_key[fb.mediaKey] = fb
    profile.explicitTitleFeedback = list(feedback_by_key.values())

    facets_by_key: Dict[str, UserFacetRecord] = {
        f.facetKey: f
        for f in profile.facets
        if not f.facetKey.startswith("explicit:title:")
    }
    explicit_facets: List[UserFacetRecord] = []
    # Authoritatively synchronize disliked/liked title facets without allowing model demotion or >200 facet overflow
    for fb in sorted(profile.explicitTitleFeedback, key=lambda f: f.updatedAtMs, reverse=True):
        key = f"explicit:title:{fb.mediaKey}"
        ftype: FacetType = "EXPLICIT_LIKE" if fb.reaction == "LIKE" else "EXPLICIT_DISLIKE"
        score = 1.0 if fb.reaction == "LIKE" else -1.0
        explicit_facets.append(
            UserFacetRecord(
                facetKey=key,
                facetType=ftype,
                surfaceScope="MOVIES",
                displayLabel=(fb.title or fb.mediaKey)[:120],
                score=score,
                confidence=1.0,
                provenance="explicit_user_feedback",
                evidenceSummary=f"Explicitly {'liked' if fb.reaction == 'LIKE' else 'disliked'} by user.",
                evidenceCount=1,
                evidenceTypes=[f"TITLE_{fb.reaction}"],
                sourceEventIds=[],
                firstObservedAtMs=fb.updatedAtMs,
                lastObservedAtMs=fb.updatedAtMs,
                hasBehavioralEvidence=True,
                decayHalfLifeDays=365.0,
                includeInAssistantContext=True,
                isSuppressedByUser=False,
            )
        )
    explicit_budget = min(len(explicit_facets), 180)
    remaining_budget = max(0, 180 - explicit_budget)
    inferred_sorted = sorted(
        facets_by_key.values(),
        key=lambda f: abs(f.score) * f.confidence,
        reverse=True,
    )[:remaining_budget]
    profile.facets = (explicit_facets[:explicit_budget] + inferred_sorted)[:200]
    return profile


def apply_deterministic_signals(
    profile: CloudUserProfile,
    events: List[EiSignalEvent],
    *,
    now_ms: Optional[int] = None,
) -> CloudUserProfile:
    """Applies local/offline-safe deterministic understanding updates from a list of signals."""
    cur_ms = now_ms or int(time.time() * 1000)
    updated = profile.model_copy(deep=True)
    facets: Dict[str, UserFacetRecord] = {f.facetKey: f for f in updated.facets}
    feedback_map: Dict[str, ExplicitTitleFeedbackRecord] = {
        f.mediaKey: f for f in updated.explicitTitleFeedback
    }

    # Apply half-life decay to existing non-explicit facets
    for key, f in list(facets.items()):
        if f.facetType in ("EXPLICIT_LIKE", "EXPLICIT_DISLIKE"):
            continue
        if f.expiresAtMs and cur_ms > f.expiresAtMs:
            facets.pop(key, None)
            continue
        age_days = max(0.0, (cur_ms - f.lastObservedAtMs) / _MS_PER_DAY) if f.lastObservedAtMs > 0 else 0.0
        if age_days > 0.25:
            hl = max(1.0, f.decayHalfLifeDays or _half_life_for_facet_type(f.facetType))
            decay = math.pow(0.5, age_days / hl)
            f.score = round(f.score * decay, 4)

    for ev in sorted(events, key=lambda e: e.createdAtMs):
        stype = ev.signalType.strip().upper()
        meta = ev.metadata if isinstance(ev.metadata, dict) else {}

        # Explicit title reaction tracking
        if stype in ("TITLE_LIKE", "TITLE_DISLIKE"):
            media_key = str(meta.get("mediaKey") or ev.targetKey or "").strip()
            if media_key:
                reaction = "LIKE" if stype == "TITLE_LIKE" else "DISLIKE"
                prev_fb = feedback_map.get(media_key)
                if prev_fb is None or ev.createdAtMs >= prev_fb.updatedAtMs:
                    feedback_map[media_key] = ExplicitTitleFeedbackRecord(
                        mediaKey=media_key,
                        compositeId=str(meta.get("compositeId") or ""),
                        providerId=str(meta.get("providerId") or "moviebox"),
                        titleId=str(meta.get("titleId") or ""),
                        canonicalId=str(meta.get("canonicalId") or ""),
                        kind=str(meta.get("kind") or "movie"),
                        title=str(meta.get("title") or ev.targetKey or media_key)[:240],
                        reaction=reaction,  # type: ignore[arg-type]
                        genres=[str(g) for g in (meta.get("genres") or ev.topics)][:20],
                        updatedAtMs=ev.createdAtMs or cur_ms,
                    )
            updated.totalSignalsProcessed += 1
            continue

        # Weak search intent updates (capped carefully so single search never looks enduring)
        if stype in _WEAK_INTENT_SIGNALS:
            delta = _WEAK_INTENT_SIGNALS[stype] * _clamp(ev.strength, 0.2, 2.0)
            for topic in ev.topics[:6]:
                clean_topic = _normalize_topic(topic)
                if not clean_topic:
                    continue
                fkey = f"intent:{ev.surfaceScope.lower()}:{clean_topic}"
                existing = facets.get(fkey)
                if existing is None:
                    facets[fkey] = UserFacetRecord(
                        facetKey=fkey,
                        facetType="SHORT_TERM_INTENT",
                        surfaceScope=ev.surfaceScope,
                        displayLabel=clean_topic,
                        score=min(_SEARCH_ONLY_SCORE_CAP, round(delta, 4)),
                        confidence=min(_SEARCH_ONLY_CONFIDENCE_CAP, 0.25),
                        provenance="search_intent",
                        evidenceSummary="Recent search query intent.",
                        evidenceCount=1,
                        evidenceTypes=[stype],
                        sourceEventIds=[ev.eventId],
                        firstObservedAtMs=ev.createdAtMs or cur_ms,
                        lastObservedAtMs=ev.createdAtMs or cur_ms,
                        expiresAtMs=(ev.createdAtMs or cur_ms) + 7 * 86_400_000,
                        hasBehavioralEvidence=False,
                        decayHalfLifeDays=7.0,
                        includeInAssistantContext=False,
                    )
                else:
                    existing.score = round(min(
                        _SEARCH_ONLY_SCORE_CAP if not existing.hasBehavioralEvidence else 3.0,
                        existing.score + delta,
                    ), 4)
                    existing.confidence = round(min(
                        _SEARCH_ONLY_CONFIDENCE_CAP if not existing.hasBehavioralEvidence else 0.95,
                        existing.confidence + 0.08,
                    ), 3)
                    existing.evidenceCount += 1
                    existing.lastObservedAtMs = max(existing.lastObservedAtMs, ev.createdAtMs or cur_ms)
                    if stype not in existing.evidenceTypes:
                        existing.evidenceTypes.append(stype)
                    if ev.eventId not in existing.sourceEventIds:
                        existing.sourceEventIds = (existing.sourceEventIds + [ev.eventId])[-24:]
            updated.totalSignalsProcessed += 1
            continue

        pos_weight = _BEHAVIORAL_POSITIVE_SIGNALS.get(stype)
        neg_weight = _BEHAVIORAL_NEGATIVE_SIGNALS.get(stype)
        if pos_weight is not None or neg_weight is not None:
            is_positive = pos_weight is not None
            raw_delta = (pos_weight if is_positive else -(neg_weight or 0.5)) * _clamp(ev.strength, 0.2, 2.5)
            for topic in ev.topics[:8]:
                clean_topic = _normalize_topic(topic)
                if not clean_topic:
                    continue
                fkey = f"interest:{ev.surfaceScope.lower()}:{clean_topic}"
                existing = facets.get(fkey)
                if existing is None:
                    ftype: FacetType = "AVOIDANCE" if (not is_positive and stype in ("MOVIE_HIDE", "SERIES_MUTE")) else (
                        "ENDURING_INTEREST" if stype in ("WATCH_COMPLETED", "REWATCH", "WATCHLIST_ADD") else "ACTIVE_GOAL"
                    )
                    facets[fkey] = UserFacetRecord(
                        facetKey=fkey,
                        facetType=ftype,
                        surfaceScope=ev.surfaceScope,
                        displayLabel=clean_topic,
                        score=round(_clamp(raw_delta, -3.0, 3.0), 4),
                        confidence=round(0.45 if stype in ("WATCH_COMPLETED", "REWATCH", "WATCHLIST_ADD") else 0.30, 3),
                        provenance="behavioral_signals",
                        evidenceSummary=f"Supported by {stype}.",
                        evidenceCount=1,
                        evidenceTypes=[stype],
                        sourceEventIds=[ev.eventId],
                        firstObservedAtMs=ev.createdAtMs or cur_ms,
                        lastObservedAtMs=ev.createdAtMs or cur_ms,
                        hasBehavioralEvidence=True,
                        decayHalfLifeDays=_half_life_for_facet_type(ftype),
                        includeInAssistantContext=True,
                    )
                else:
                    if existing.facetType in ("EXPLICIT_LIKE", "EXPLICIT_DISLIKE"):
                        continue
                    existing.hasBehavioralEvidence = True
                    existing.score = round(_clamp(existing.score + raw_delta * 0.65, -4.0, 5.0), 4)
                    if stype not in existing.evidenceTypes:
                        existing.evidenceTypes.append(stype)
                    if ev.eventId not in existing.sourceEventIds:
                        existing.sourceEventIds = (existing.sourceEventIds + [ev.eventId])[-24:]
                    existing.evidenceCount += 1
                    existing.lastObservedAtMs = max(existing.lastObservedAtMs, ev.createdAtMs or cur_ms)
                    type_diversity = len(existing.evidenceTypes)
                    existing.confidence = round(min(0.96, 0.28 + 0.14 * type_diversity + 0.04 * min(existing.evidenceCount, 10)), 3)
                    if existing.confidence >= 0.62 and existing.score >= 0.85 and type_diversity >= 2:
                        existing.facetType = "ENDURING_INTEREST"
                        existing.decayHalfLifeDays = 30.0
                    existing.includeInAssistantContext = existing.confidence >= 0.40 and existing.score >= 0.30

            # Also update genre preferences directly
            if ev.surfaceScope in ("MOVIES", "ALL") or ev.isMediaCue:
                for topic in ev.topics[:8]:
                    ct = _normalize_topic(topic)
                    if not ct:
                        continue
                    prev_g = float(updated.genrePreferences.get(ct, 0.0))
                    updated.genrePreferences[ct] = round(_clamp(prev_g + raw_delta * 0.5, -5.0, 6.0), 3)

        updated.totalSignalsProcessed += 1

    updated.facets = sorted(facets.values(), key=lambda f: abs(f.score) * f.confidence, reverse=True)[:180]
    updated.explicitTitleFeedback = list(feedback_map.values())
    updated = _ensure_authoritative_explicit_facets(updated)
    updated.profileVersion = max(1, updated.profileVersion + (1 if events else 0))
    updated.updatedAtMs = cur_ms
    return updated


class _InferredFacetOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    facetKey: str = ""
    facetType: str = "ENDURING_INTEREST"
    surfaceScope: str = ""
    displayLabel: str = ""
    score: float = 0.5
    confidence: float = 0.55
    evidenceSummary: str = ""
    sourceEventIds: List[str] = Field(default_factory=list)

    @field_validator("score", "confidence")
    @classmethod
    def _default_non_finite(cls, value: float, info: ValidationInfo) -> float:
        return value if math.isfinite(value) else cls.model_fields[info.field_name].default


class _CloudProfileSynthesisOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    narrativePreferences: Dict[str, float] = Field(default_factory=dict)
    tonalPreferences: Dict[str, float] = Field(default_factory=dict)
    characterDynamics: Dict[str, float] = Field(default_factory=dict)
    pacingPreferences: Dict[str, float] = Field(default_factory=dict)
    settingPreferences: Dict[str, float] = Field(default_factory=dict)
    regionalPreferences: Dict[str, float] = Field(default_factory=dict)
    avoidancePreferences: Dict[str, float] = Field(default_factory=dict)
    inferredFacets: List[_InferredFacetOutput] = Field(default_factory=list, max_length=16)
    summaryNarrative: str = Field(default="", max_length=700)


def _sanitize_weight_map(raw: Dict[str, float], limit: int = 12) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in list(raw.items())[:limit]:
        clean_k = _normalize_topic(k).replace(" ", "_")
        if not clean_k:
            continue
        try:
            fval = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fval):
            continue
        out[clean_k] = round(_clamp(fval, -3.0, 3.0), 3)
    return out


async def synthesize_user_understanding(
    scope_key: str,
    *,
    new_events: Optional[List[EiSignalEvent]] = None,
    seed_profile: Optional[CloudUserProfile] = None,
    use_cloud_model: bool = True,
    force_refresh: bool = False,
) -> Tuple[CloudUserProfile, bool]:
    """
    Merges newly synced signals + optional seed profile into authoritative CloudUserProfile
    and runs Gemini user_understanding synthesis when meaningful signal evidence is present.
    """
    repo = get_ei_repository()
    existing = repo.get_profile(scope_key)
    base = existing or seed_profile or CloudUserProfile(scopeKey=scope_key)
    base.scopeKey = scope_key

    # Reconcile explicit feedback if seed_profile has newer reactions
    if seed_profile is not None and existing is not None:
        merged_fb: Dict[str, ExplicitTitleFeedbackRecord] = {f.mediaKey: f for f in base.explicitTitleFeedback}
        for sfb in seed_profile.explicitTitleFeedback:
            cur_fb = merged_fb.get(sfb.mediaKey)
            if cur_fb is None or sfb.updatedAtMs > cur_fb.updatedAtMs:
                merged_fb[sfb.mediaKey] = sfb
        base.explicitTitleFeedback = list(merged_fb.values())
        base.profileVersion = max(base.profileVersion, seed_profile.profileVersion)

    events = new_events or []
    updated = apply_deterministic_signals(base, events)

    if not use_cloud_model:
        saved = repo.save_profile(scope_key, updated)
        return saved, False

    gw = get_model_gateway()
    if gw.get_policy().globalPaused:
        saved = repo.save_profile(scope_key, updated)
        return saved, False

    recent_signals = repo.list_recent_signals(scope_key, limit=40)
    should_run_cloud = len(recent_signals) >= 2 or len(updated.explicitTitleFeedback) >= 1
    if not should_run_cloud:
        saved = repo.save_profile(scope_key, updated)
        return saved, False

    movies_signals = [
        s for s in recent_signals
        if s.surfaceScope in ("MOVIES", "ALL") or s.isMediaCue
    ]
    library_signals = [
        s for s in recent_signals
        if s.surfaceScope == "LIBRARY" and not s.isMediaCue
    ]
    signal_scope_by_id: Dict[str, str] = {
        s.eventId: ("MOVIES" if s.isMediaCue and s.surfaceScope == "LIBRARY" else s.surfaceScope)
        for s in recent_signals
    }
    has_movies_evidence = bool(
        movies_signals
        or updated.explicitTitleFeedback
        or any(f.surfaceScope in ("MOVIES", "ALL") for f in updated.facets)
    )

    digest_payload = {
        "explicitLikes": [
            {"title": fb.title, "genres": fb.genres[:6]}
            for fb in updated.explicitTitleFeedback if fb.reaction == "LIKE"
        ][:15],
        "explicitDislikes": [
            {"title": fb.title, "genres": fb.genres[:6]}
            for fb in updated.explicitTitleFeedback if fb.reaction == "DISLIKE"
        ][:15],
        "moviesGenrePreferences": dict(list(updated.genrePreferences.items())[:15]),
        "moviesSignals": [
            {
                "eventId": s.eventId,
                "type": s.signalType,
                "scope": "MOVIES" if s.isMediaCue else s.surfaceScope,
                "topics": s.topics[:6],
                "strength": s.strength,
            }
            for s in movies_signals[:30]
        ],
        "librarySignals": [
            {
                "eventId": s.eventId,
                "type": s.signalType,
                "scope": s.surfaceScope,
                "topics": s.topics[:6],
                "strength": s.strength,
            }
            for s in library_signals[:20]
        ],
    }
    system_inst = (
        "You are Laterbox's User Understanding synthesis engine. Infer structured, evidence-grounded user taste dimensions "
        "from the provided behavioral digest. Keep Movies/TV discovery signals strictly separated from Inbox/Library reading signals: "
        "derive narrativePreferences, tonalPreferences, characterDynamics, pacingPreferences, settingPreferences, regionalPreferences, "
        "and avoidancePreferences ONLY from moviesSignals and explicitLikes/explicitDislikes. For each inferredFacets item "
        "({facetKey, facetType, surfaceScope, displayLabel, score, confidence, evidenceSummary, sourceEventIds}), set surfaceScope "
        "to 'MOVIES' if supported by moviesSignals, 'LIBRARY' if supported solely by librarySignals, or 'ALL' only when both surfaces contribute. "
        "Rules: 1) Do NOT invent preferences unsupported by signals. 2) NEVER contradict or overturn explicitLikes/explicitDislikes. "
        "3) Distinguish enduring interests from short-term search intent; treat single searches or early exits cautiously. "
        "4) Write summaryNarrative as a concise 1-2 sentence plain-language taste summary with zero technical jargon. Output JSON only."
    )

    try:
        cache_key = (
            None
            if force_refresh
            else gw.make_cache_key(
                "user_synth",
                {"scope": scope_key, "ver": updated.profileVersion, "digest": digest_payload},
            )
        )
        res = await gw.generate_structured(
            options=GatewayRequestOptions(
                task="user_understanding",
                priority=TaskPriority.USER_UNDERSTANDING,
                cacheKey=cache_key,
                cacheTtlSec=0.0 if force_refresh else 300.0,
            ),
            system_instruction=system_inst,
            contents=[{"role": "user", "parts": [{"text": json.dumps(digest_payload, ensure_ascii=False)}]}],
            response_schema_model=_CloudProfileSynthesisOutput,
            temperature=0.2,
            max_output_tokens=2048,
        )
        if isinstance(res.parsedJson, dict):
            parsed = _CloudProfileSynthesisOutput.model_validate(res.parsedJson)
            if has_movies_evidence:
                updated.narrativePreferences = _sanitize_weight_map(parsed.narrativePreferences)
                updated.tonalPreferences = _sanitize_weight_map(parsed.tonalPreferences)
                updated.characterDynamics = _sanitize_weight_map(parsed.characterDynamics)
                updated.pacingPreferences = _sanitize_weight_map(parsed.pacingPreferences)
                updated.settingPreferences = _sanitize_weight_map(parsed.settingPreferences)
                updated.regionalPreferences = _sanitize_weight_map(parsed.regionalPreferences)
                updated.avoidancePreferences = _sanitize_weight_map(parsed.avoidancePreferences)
            if parsed.summaryNarrative.strip():
                updated.summaryNarrative = parsed.summaryNarrative.strip()[:700]

            facets_map = {f.facetKey: f for f in updated.facets}
            now_ms = int(time.time() * 1000)
            valid_types = {
                "ENDURING_INTEREST", "ACTIVE_GOAL", "SHORT_TERM_INTENT",
                "TONAL_PREFERENCE", "NARRATIVE_PREFERENCE", "CHARACTER_PREFERENCE",
                "PACING_PREFERENCE", "SETTING_PREFERENCE", "REGIONAL_PREFERENCE", "AVOIDANCE",
            }
            for facet in parsed.inferredFacets[:12]:
                fkey = _normalize_topic(facet.facetKey).replace(" ", "_")
                label = (facet.displayLabel or fkey).strip()[:120]
                if not fkey or not label:
                    continue
                if fkey.startswith("explicit:"):
                    continue
                ftype = facet.facetType.upper()
                if ftype not in valid_types:
                    ftype = "ENDURING_INTEREST"
                fscore = _clamp(facet.score or 0.5, -3.0, 4.0)
                fconf = _clamp(facet.confidence or 0.55, 0.1, 0.92)
                src_ids = [event_id[:120] for event_id in facet.sourceEventIds if event_id.strip()][:12]
                src_scopes = {signal_scope_by_id[eid] for eid in src_ids if eid in signal_scope_by_id}
                declared_scope = facet.surfaceScope.strip().upper()
                if src_scopes == {"LIBRARY"}:
                    inferred_scope = "LIBRARY"
                elif src_scopes == {"MOVIES"}:
                    inferred_scope = "MOVIES"
                elif "MOVIES" in src_scopes and "LIBRARY" in src_scopes:
                    inferred_scope = "ALL"
                elif src_scopes == {"ALL"}:
                    inferred_scope = "ALL"
                elif declared_scope in ("LIBRARY", "MOVIES", "ALL"):
                    if declared_scope == "LIBRARY":
                        inferred_scope = "LIBRARY"
                    elif not has_movies_evidence and library_signals:
                        inferred_scope = "LIBRARY"
                    elif declared_scope == "ALL" and not library_signals:
                        inferred_scope = "MOVIES"
                    else:
                        inferred_scope = declared_scope
                else:
                    inferred_scope = "MOVIES" if has_movies_evidence else "LIBRARY"

                scoped_key = f"cloud:{inferred_scope.lower()}:{fkey}"
                facets_map[scoped_key] = UserFacetRecord(
                    facetKey=scoped_key,
                    facetType=ftype,  # type: ignore[arg-type]
                    surfaceScope=inferred_scope,  # type: ignore[arg-type]
                    displayLabel=label,
                    score=round(fscore, 3),
                    confidence=round(fconf, 3),
                    provenance=f"cloud_model:{res.model}",
                    evidenceSummary=facet.evidenceSummary[:300],
                    evidenceCount=max(1, len(src_ids)),
                    evidenceTypes=["CLOUD_SYNTHESIS"],
                    sourceEventIds=src_ids,
                    firstObservedAtMs=now_ms,
                    lastObservedAtMs=now_ms,
                    hasBehavioralEvidence=True,
                    decayHalfLifeDays=_half_life_for_facet_type(ftype),  # type: ignore[arg-type]
                    includeInAssistantContext=fconf >= 0.45,
                )
            updated.facets = sorted(facets_map.values(), key=lambda x: abs(x.score) * x.confidence, reverse=True)[:180]
            updated = _ensure_authoritative_explicit_facets(updated)
            updated.modelVersion = res.model
            updated.lastCloudSynthesisAtMs = now_ms
            updated.profileVersion += 1
            saved = repo.save_profile(scope_key, updated)
            return saved, True
    except GatewayError as exc:
        logger.debug("Cloud understanding synthesis skipped (%s): %s", scope_key, exc.kind.value)
    except Exception as exc:
        logger.debug("Cloud understanding fallback (%s): %s", scope_key, type(exc).__name__)

    saved = repo.save_profile(scope_key, updated)
    return saved, False


def build_controlled_assistant_context(
    scope_key: str,
    *,
    personal_context_enabled: bool,
    remote_intelligence_enabled: bool = True,
    max_items: int = 8,
) -> Dict[str, Any]:
    """
    Produces bounded, privacy-safe Assistant EI context strictly respecting the user's
    `assistantPersonalContextEnabled` preference without exposing raw signal logs.
    """
    if not personal_context_enabled or not remote_intelligence_enabled:
        return {
            "permitted": False,
            "scopeKey": scope_key,
            "summaryBlock": "",
            "interests": [],
            "tonalAndNarrativeCues": [],
            "explicitLikes": [],
            "explicitDislikes": [],
            "profileVersion": 0,
        }

    repo = get_ei_repository()
    profile = repo.get_profile(scope_key)
    if profile is None:
        return {
            "permitted": True,
            "scopeKey": scope_key,
            "summaryBlock": "",
            "interests": [],
            "tonalAndNarrativeCues": [],
            "explicitLikes": [],
            "explicitDislikes": [],
            "profileVersion": 0,
        }

    interest_facets = sorted(
        (
            f for f in profile.facets
            if not f.isSuppressedByUser
            and f.facetType in ("ENDURING_INTEREST", "ACTIVE_GOAL", "SETTING_PREFERENCE", "REGIONAL_PREFERENCE")
            and f.includeInAssistantContext
            and f.hasBehavioralEvidence
            and f.confidence >= 0.40
            and f.score >= 0.30
        ),
        key=lambda f: f.score * f.confidence,
        reverse=True,
    )[:max_items]
    interests = [f.displayLabel for f in interest_facets]

    weighted_cues: Dict[str, float] = {}
    for pref_map in (profile.narrativePreferences, profile.tonalPreferences, profile.characterDynamics):
        for k, v in pref_map.items():
            if v > 0.3:
                weighted_cues[k] = max(weighted_cues.get(k, 0.0), float(v))
    cues = [
        k for k, _ in sorted(weighted_cues.items(), key=lambda kv: (-kv[1], kv[0]))
    ][:max_items]
    likes = [fb.title for fb in sorted(profile.explicitTitleFeedback, key=lambda x: x.updatedAtMs, reverse=True) if fb.reaction == "LIKE" and fb.title][:8]
    dislikes = [fb.title for fb in sorted(profile.explicitTitleFeedback, key=lambda x: x.updatedAtMs, reverse=True) if fb.reaction == "DISLIKE" and fb.title][:8]

    parts: List[str] = []
    if profile.summaryNarrative:
        parts.append(f"Taste overview: {profile.summaryNarrative}")
    if interests:
        parts.append("Key interests: " + ", ".join(interests[:6]))
    if cues:
        parts.append("Preferred storytelling & tone: " + ", ".join(c.replace("_", " ") for c in cues[:6]))
    if likes:
        parts.append("Explicitly liked titles: " + ", ".join(likes[:5]))
    if dislikes:
        parts.append("Explicitly disliked (avoid recommending): " + ", ".join(dislikes[:5]))

    return {
        "permitted": True,
        "scopeKey": scope_key,
        "summaryBlock": "\n".join(parts),
        "interests": interests,
        "tonalAndNarrativeCues": cues,
        "explicitLikes": likes,
        "explicitDislikes": dislikes,
        "profileVersion": profile.profileVersion,
    }
