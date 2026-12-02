"""Cloud User Understanding Engine for EI 3.0.

Transforms comprehensive behavioural event history into a versioned UserUnderstandingProfileV3
using incremental deterministic accumulation + task-appropriate Gemini synthesis:
- `user_understanding` (`gemini-4-hydrogen` + explicit configured fallbacks) for deep reconstruction
- `routine_extraction` (`gemini-3.5-flash-lite`) for lightweight incremental synthesis
"""

from __future__ import annotations

import json
import logging
import math
import time
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from ei.v3_models import (
    EiV3Event,
    EmergingInterestV3,
    ProfileEvidenceV3,
    SessionIntentStateV3,
    UserUnderstandingProfileV3,
)
from ei.v3_repository import get_ei_v3_repository
from gateway import GatewayError, GatewayRequestOptions, TaskPriority, get_model_gateway

logger = logging.getLogger("laterbox_ei.v3_understanding")

_POSITIVE_WEIGHTS: Dict[str, float] = {
    "TITLE_LIKE": 1.6,
    "WATCH_COMPLETED": 1.5,
    "STORY_COMPLETED": 1.35,
    "EPISODE_COMPLETED": 1.25,
    "REWATCH": 1.65,
    "MANUAL_WATCHED": 0.9,
    "WATCHLIST_ADD": 0.95,
    "REMINDER_SET": 0.85,
    "MOVIE_DOWNLOAD": 0.95,
    "DOWNLOAD_COMPLETED": 1.0,
    "OFFLINE_PLAYBACK": 0.95,
    "TITLE_SHARE": 1.0,
    "COLLECTION_ADD": 0.9,
    "RECOMMENDATION_SELECTED": 0.85,
    "SURPRISE_ME_OPENED": 0.55,
    "AUTOPLAY_ACCEPTED": 0.75,
    "WATCH_PROGRESS": 0.65,
    "PLAYBACK_START": 0.35,
    "EPISODE_RESUMED": 0.45,
    "DETAIL_OPEN": 0.25,
    "TITLE_SELECTED": 0.25,
    "SEARCH_RESULT_OPENED": 0.40,
    "LINK_SAVE": 0.55,
    "LINK_READ": 0.60,
}

_NEGATIVE_WEIGHTS: Dict[str, float] = {
    "TITLE_DISLIKE": 1.6,
    "MOVIE_HIDE": 1.3,
    "RECOMMENDATION_DISMISSED": 1.1,
    "SERIES_MUTE": 1.0,
    "CONTINUE_WATCHING_REMOVE": 0.65,
    "EARLY_PLAYBACK_EXIT": 0.45,
    "PLAYBACK_ABANDONED": 0.45,
    "AUTOPLAY_REJECTED": 0.35,
    "SEARCH_ABANDONED": 0.20,
}

_SEARCH_SIGNALS = {"SEARCH_QUERY", "SEARCH_INITIATED", "SEARCH_REFINEMENT"}


def _clean_key(raw: str) -> str:
    return (raw or "").strip().lower()[:80]


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _decay_map(weights: Dict[str, float], factor: float) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in weights.items():
        nv = round(float(v) * factor, 4)
        if abs(nv) >= 0.05:
            out[k] = nv
    return out


class _GeminiUserSynthesisV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    summaryNarrative: str = Field(default="", max_length=900)
    explorationAppetite: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=0.65, ge=0.0, le=1.0)
    longTermInterests: Dict[str, float] = Field(default_factory=dict)
    recentInterests: Dict[str, float] = Field(default_factory=dict)
    inferredPreferences: Dict[str, float] = Field(default_factory=dict)
    negativePreferences: Dict[str, float] = Field(default_factory=dict)
    storytellingStyles: Dict[str, float] = Field(default_factory=dict)
    pacingPreferences: Dict[str, float] = Field(default_factory=dict)
    moodPreferences: Dict[str, float] = Field(default_factory=dict)
    creatorAffinities: Dict[str, float] = Field(default_factory=dict)
    franchiseAffinities: Dict[str, float] = Field(default_factory=dict)
    languagePreferences: Dict[str, float] = Field(default_factory=dict)
    emergingInterests: List[Dict[str, Any]] = Field(default_factory=list, max_length=12)
    sessionIntentLabel: str = Field(default="", max_length=160)
    sessionIntentClassification: str = Field(default="UNKNOWN", max_length=48)
    sessionIntentConfidence: float = Field(default=0.4, ge=0.0, le=1.0)


def _sanitize_map(raw: Dict[str, float], *, lo: float = -3.0, hi: float = 5.0, limit: int = 20) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in list(raw.items())[:limit]:
        ck = _clean_key(k).replace(" ", "_")
        if not ck:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        out[ck] = round(_clamp(fv, lo, hi), 3)
    return out


def apply_events_deterministic_v3(
    profile: UserUnderstandingProfileV3,
    events: List[EiV3Event],
    *,
    now_ms: Optional[int] = None,
) -> UserUnderstandingProfileV3:
    """Updates recent interests, session intent, and explicit/negative signals safely without overreacting to single clicks."""
    cur_ms = now_ms or int(time.time() * 1000)
    updated = profile.model_copy(deep=True)
    if not events:
        return updated

    age_hours = max(0.0, (cur_ms - updated.updatedAtMs) / 3_600_000.0) if updated.updatedAtMs > 0 else 0.0
    if age_hours >= 6.0:
        recent_decay = math.pow(0.5, age_hours / (7.0 * 24.0))
        updated.recentInterests = _decay_map(updated.recentInterests, recent_decay)

    queries: List[str] = list(updated.sessionIntent.recentQueries)
    explored: List[str] = list(updated.sessionIntent.exploredMediaKeys)
    abandoned: List[str] = list(updated.sessionIntent.abandonedMediaKeys)
    evidence_refs: List[ProfileEvidenceV3] = list(updated.evidenceRefs)
    session_id = updated.sessionIntent.sessionId

    for ev in sorted(events, key=lambda e: e.createdAtMs):
        stype = ev.signalType.strip().upper()
        if ev.sessionId:
            session_id = ev.sessionId
        meta = ev.metadata if isinstance(ev.metadata, dict) else {}

        if stype in _SEARCH_SIGNALS and ev.searchQuery:
            q = ev.searchQuery.strip()[:120]
            if q and (not queries or queries[-1] != q):
                queries.append(q)
                queries = queries[-20:]
            for tok in q.lower().split()[:5]:
                clean_tok = _clean_key(tok)
                if len(clean_tok) >= 3:
                    prev = updated.recentInterests.get(clean_tok, 0.0)
                    # Capped so a single search stays exploratory rather than overwriting long-term profile
                    updated.recentInterests[clean_tok] = round(min(1.5, prev + 0.25), 3)

        if ev.targetKey and stype in ("DETAIL_OPEN", "TITLE_SELECTED", "PLAYBACK_START", "SEARCH_RESULT_OPENED"):
            if ev.targetKey not in explored:
                explored.append(ev.targetKey)
                explored = explored[-32:]

        if stype in ("EARLY_PLAYBACK_EXIT", "PLAYBACK_ABANDONED") and ev.targetKey:
            if ev.targetKey not in abandoned:
                abandoned.append(ev.targetKey)
                abandoned = abandoned[-16:]

        pos_w = _POSITIVE_WEIGHTS.get(stype)
        neg_w = _NEGATIVE_WEIGHTS.get(stype)

        # Ignore ultra-brief (<20s) buffered/paused ticks with zero watch progress so accidental opens don't skew taste
        watch_ms = ev.actualWatchDurationMs or 0
        if stype == "PLAYBACK_PAUSED" and watch_ms < 20_000:
            pos_w = None

        if pos_w is not None:
            delta = pos_w * _clamp(ev.strength, 0.2, 2.5)
            for topic in ev.topics[:8]:
                ct = _clean_key(topic)
                if not ct:
                    continue
                if stype == "TITLE_LIKE":
                    updated.explicitPreferences[ct] = round(_clamp(updated.explicitPreferences.get(ct, 0.0) + delta, -5.0, 5.0), 3)
                else:
                    updated.recentInterests[ct] = round(_clamp(updated.recentInterests.get(ct, 0.0) + delta * 0.65, 0.0, 5.0), 3)
                if stype in ("WATCH_COMPLETED", "STORY_COMPLETED", "REWATCH", "WATCHLIST_ADD", "TITLE_LIKE"):
                    updated.longTermInterests[ct] = round(_clamp(updated.longTermInterests.get(ct, 0.0) + delta * 0.45, 0.0, 6.0), 3)

            lang = str(meta.get("language") or "").strip().lower()
            if lang and stype in ("WATCH_COMPLETED", "PLAYBACK_START", "DOWNLOAD_COMPLETED"):
                updated.languagePreferences[lang] = round(min(4.0, updated.languagePreferences.get(lang, 0.0) + 0.4), 3)

        elif neg_w is not None:
            delta = neg_w * _clamp(ev.strength, 0.2, 2.5)
            if stype in ("TITLE_DISLIKE", "MOVIE_HIDE", "RECOMMENDATION_DISMISSED") and ev.targetKey:
                updated.negativePreferences[f"title:{ev.targetKey}"] = round(min(5.0, delta), 3)
            for topic in ev.topics[:6]:
                ct = _clean_key(topic)
                if ct:
                    updated.negativePreferences[ct] = round(min(4.0, updated.negativePreferences.get(ct, 0.0) + delta * 0.5), 3)

        evidence_refs.append(
            ProfileEvidenceV3(
                eventId=ev.eventId,
                signalType=stype,
                summary=(ev.searchQuery or ev.targetKey or stype)[:180],
                observedAtMs=ev.createdAtMs or cur_ms,
            )
        )

    # Derive session classification cleanly
    s_class = "CASUAL_BROWSING"
    if len(queries) >= 2 and explored:
        s_class = "STRONG_VIEWING_INTENT"
    elif abandoned and not queries:
        s_class = "ABANDONED_EXPLORATION"
    elif queries or len(explored) >= 2:
        s_class = "EXPLORING"

    updated.sessionIntent = SessionIntentStateV3(
        sessionId=session_id,
        intentLabel=(queries[-1] if queries else (explored[-1] if explored else "")),
        intentConfidence=0.72 if s_class == "STRONG_VIEWING_INTENT" else (0.45 if queries or explored else 0.2),
        recentQueries=queries,
        exploredMediaKeys=explored,
        abandonedMediaKeys=abandoned,
        classification=s_class,  # type: ignore[arg-type]
        updatedAtMs=cur_ms,
    )
    updated.evidenceRefs = evidence_refs[-40:]
    updated.updatedAtMs = cur_ms
    return updated


async def synthesize_user_understanding_v3(
    scope_key: str,
    *,
    force_cloud: bool = False,
    mode: str = "incremental",
) -> Tuple[UserUnderstandingProfileV3, bool]:
    """
    Runs asynchronous Cloud User Understanding synthesis over persisted v3 events & feedback metrics.
    Uses `routine_extraction` (gemini-3.5-flash-lite) for lightweight incremental synthesis or
    `user_understanding` (gemini-4-hydrogen + configured fallbacks) for deep synthesis.
    Never invents assumptions without behavioural evidence and never destroys valid profiles on Gemini failure.
    """
    repo = get_ei_v3_repository()
    consent = repo.get_consent(scope_key)
    existing = repo.get_profile(scope_key) or UserUnderstandingProfileV3(
        scopeKey=scope_key,
        consentActive=consent.cloudPersonalizationConsent,
    )
    if not consent.cloudPersonalizationConsent:
        existing.consentActive = False
        existing.dirty = False
        return existing, False

    recent_events = repo.list_recent_events(scope_key, limit=120)
    updated = apply_events_deterministic_v3(existing, recent_events[-30:] if recent_events else [])

    gw = get_model_gateway()
    policy = gw.get_policy()
    if policy.globalPaused or not policy.eiV3Enabled:
        saved = repo.save_profile(scope_key, updated)
        return saved, False

    now_ms = int(time.time() * 1000)
    age_sec = (now_ms - updated.lastSynthesizedAtMs) / 1000.0 if updated.lastSynthesizedAtMs > 0 else 1e9
    should_call_gemini = force_cloud or (
        len(recent_events) >= 2
        and (
            updated.dirtySignalCount >= policy.userUnderstandingMinSignalsForRefresh
            or age_sec >= policy.userUnderstandingRefreshIntervalSec
            or updated.lastSynthesizedAtMs == 0
        )
    )
    if not should_call_gemini:
        saved = repo.save_profile(scope_key, updated)
        return saved, False

    eval_metrics = repo.get_evaluation_metrics(scope_key)
    digest = {
        "surfaceMix": list({e.surfaceScope for e in recent_events}),
        "recentSearches": [
            {"q": e.searchQuery, "surface": e.surfaceScope, "filters": e.searchFilters, "ts": e.createdAtMs}
            for e in recent_events
            if e.searchQuery
        ][-15:],
        "recentSignals": [
            {
                "id": e.eventId,
                "type": e.signalType,
                "surface": e.sourceSurface or e.surfaceScope,
                "targetKey": e.targetKey,
                "topics": e.topics[:6],
                "watchMs": e.actualWatchDurationMs,
                "posMs": e.positionMs,
                "durMs": e.durationMs,
                "strength": e.strength,
            }
            for e in recent_events[-50:]
        ],
        "feedbackOutcomeSummary": {
            "opens": eval_metrics.opens,
            "dismissals": eval_metrics.dismissals,
            "completions": eval_metrics.completions,
            "openRate": eval_metrics.openRate,
        },
        "existingProfile": {
            "longTerm": dict(list(updated.longTermInterests.items())[:12]),
            "explicit": dict(list(updated.explicitPreferences.items())[:12]),
            "negative": dict(list(updated.negativePreferences.items())[:10]),
        },
    }

    task_name = "user_understanding" if mode == "deep" else "routine_extraction"
    priority = TaskPriority.USER_UNDERSTANDING if mode == "deep" else TaskPriority.CATALOGUE_BACKGROUND
    sys_inst = (
        "You are Laterbox's Cloud User Understanding Engine. Infer an evidence-grounded structured taste profile "
        "from the anonymized behavioural chronology (zero PII). Distinguish long-term tastes from recent emerging interests, "
        "casual exploration, strong viewing intent, and abandonment. A single search or quick abandonment must NOT create "
        "a strong long-term preference. Connect thematic patterns across genres, pacing, mood, storytelling style, creators, "
        "franchises, and languages when supported by evidence. Output JSON matching _GeminiUserSynthesisV3 only."
    )

    try:
        cache_key = gw.make_cache_key(
            f"uu_v3_{mode}",
            {"scope": scope_key, "cnt": len(recent_events), "last": recent_events[-1].eventId if recent_events else "none"},
        )
        res = await gw.generate_structured(
            options=GatewayRequestOptions(
                task=task_name,  # type: ignore[arg-type]
                priority=priority,
                cacheKey=cache_key,
                cacheTtlSec=300.0,
            ),
            system_instruction=sys_inst,
            contents=[{"role": "user", "parts": [{"text": json.dumps(digest, ensure_ascii=False)}]}],
            response_schema_model=_GeminiUserSynthesisV3,
            temperature=0.2,
            max_output_tokens=1600,
        )
        if isinstance(res.parsedJson, dict):
            parsed = _GeminiUserSynthesisV3.model_validate(res.parsedJson)
            if parsed.summaryNarrative.strip():
                updated.summaryNarrative = parsed.summaryNarrative.strip()[:900]
            updated.explorationAppetite = round(_clamp(parsed.explorationAppetite, 0.0, 1.0), 3)
            updated.confidence = round(_clamp(parsed.confidence, 0.1, 0.99), 3)
            if parsed.longTermInterests:
                updated.longTermInterests = _sanitize_map(parsed.longTermInterests, lo=0.0, hi=6.0)
            if parsed.recentInterests:
                updated.recentInterests = _sanitize_map(parsed.recentInterests, lo=0.0, hi=5.0)
            if parsed.inferredPreferences:
                updated.inferredPreferences = _sanitize_map(parsed.inferredPreferences, lo=-3.0, hi=5.0)
            if parsed.negativePreferences:
                merged_neg = dict(updated.negativePreferences)
                merged_neg.update(_sanitize_map(parsed.negativePreferences, lo=0.0, hi=5.0))
                updated.negativePreferences = merged_neg
            if parsed.storytellingStyles:
                updated.storytellingStyles = _sanitize_map(parsed.storytellingStyles)
            if parsed.pacingPreferences:
                updated.pacingPreferences = _sanitize_map(parsed.pacingPreferences)
            if parsed.moodPreferences:
                updated.moodPreferences = _sanitize_map(parsed.moodPreferences)
            if parsed.creatorAffinities:
                updated.creatorAffinities = _sanitize_map(parsed.creatorAffinities)
            if parsed.franchiseAffinities:
                updated.franchiseAffinities = _sanitize_map(parsed.franchiseAffinities)
            if parsed.languagePreferences:
                updated.languagePreferences = _sanitize_map(parsed.languagePreferences)

            emerging: List[EmergingInterestV3] = []
            for raw_em in parsed.emergingInterests[:12]:
                if isinstance(raw_em, dict) and str(raw_em.get("label") or "").strip():
                    emerging.append(
                        EmergingInterestV3(
                            label=str(raw_em["label"])[:96],
                            kind=str(raw_em.get("kind") or "theme")[:48],
                            strength=_clamp(float(raw_em.get("strength") or 0.5), 0.0, 5.0),
                            confidence=_clamp(float(raw_em.get("confidence") or 0.5), 0.0, 1.0),
                            firstSeenAtMs=now_ms,
                            lastSeenAtMs=now_ms,
                        )
                    )
            if emerging:
                updated.emergingInterests = emerging

            if parsed.sessionIntentLabel.strip():
                updated.sessionIntent.intentLabel = parsed.sessionIntentLabel.strip()[:160]
                updated.sessionIntent.intentConfidence = round(_clamp(parsed.sessionIntentConfidence, 0.0, 1.0), 3)
                valid_classes = {
                    "UNKNOWN", "CASUAL_BROWSING", "EXPLORING",
                    "STRONG_VIEWING_INTENT", "REPEATED_INTEREST", "ABANDONED_EXPLORATION",
                }
                sc = parsed.sessionIntentClassification.upper()
                if sc in valid_classes:
                    updated.sessionIntent.classification = sc  # type: ignore[assignment]

            updated.modelVersion = res.model
            updated.synthesizedByModel = res.model
            updated.fallbackUsed = res.fallbackUsed
            updated.dirty = False
            updated.dirtySignalCount = 0
            updated.profileVersion += 1
            updated.lastSynthesizedAtMs = now_ms
            updated.updatedAtMs = now_ms
            saved = repo.save_profile(scope_key, updated)
            return saved, True
    except GatewayError as exc:
        logger.debug("Cloud v3 user understanding skipped (%s): %s", scope_key, exc.kind.value)
    except Exception as exc:
        logger.debug("Cloud v3 user understanding fallback (%s): %s", scope_key, type(exc).__name__)

    saved = repo.save_profile(scope_key, updated)
    return saved, False
