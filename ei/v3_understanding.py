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
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ei.v3_models import (
    MAX_PROCESSED_EVENT_IDS,
    MAX_SEMANTIC_DEDUPE_KEYS,
    CatalogRecordV3,
    EiV3Event,
    EmergingInterestV3,
    FeedbackEventV3,
    ProfileEvidenceV3,
    RegionalPreferenceEntryV3,
    SessionIntentStateV3,
    UserUnderstandingProfileV3,
)
from ei.v3_regional import normalize_language_value
from ei.v3_repository import get_ei_v3_repository
from gateway import GatewayError, GatewayRequestOptions, TaskPriority, get_model_gateway

logger = logging.getLogger("laterbox_ei.v3_understanding")

_POSITIVE_WEIGHTS: Dict[str, float] = {
    "TITLE_LIKE": 1.6,
    "EPISODE_LIKE": 1.4,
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
    "EPISODE_DISLIKE": 1.4,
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


def _coerce_emerging_interest_value(raw: Any, upper: float) -> float:
    try:
        value = float(raw or 0.5)
    except (TypeError, ValueError, OverflowError):
        return 0.5
    return _clamp(value, 0.0, upper) if math.isfinite(value) else 0.5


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
    originalLanguagePreferences: Dict[str, float] = Field(default_factory=dict)
    productionCountryPreferences: Dict[str, float] = Field(default_factory=dict)
    cinemaIndustryPreferences: Dict[str, float] = Field(default_factory=dict)
    emergingInterests: List[Dict[str, Any]] = Field(default_factory=list, max_length=12)
    sessionIntentLabel: str = Field(default="", max_length=160)
    sessionIntentClassification: str = Field(default="UNKNOWN", max_length=48)
    sessionIntentConfidence: float = Field(default=0.4, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _coerce_synthesis_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for sf, lim in (("summaryNarrative", 900), ("sessionIntentLabel", 160), ("sessionIntentClassification", 48)):
            if out.get(sf) is None:
                out[sf] = "" if sf != "sessionIntentClassification" else "UNKNOWN"
            else:
                out[sf] = str(out[sf]).strip()[:lim]
        for ff, default in (("explorationAppetite", 0.5), ("confidence", 0.65), ("sessionIntentConfidence", 0.4)):
            try:
                val = float(out.get(ff, default))
                out[ff] = _clamp(val, 0.0, 1.0) if math.isfinite(val) else default
            except (TypeError, ValueError):
                out[ff] = default
        if isinstance(out.get("emergingInterests"), list):
            out["emergingInterests"] = [x for x in out["emergingInterests"] if isinstance(x, dict)][:12]
        return out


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
        if not math.isfinite(fv):
            continue
        out[ck] = round(_clamp(fv, lo, hi), 3)
    return out


def _bump_regional_entry(
    target: Dict[str, RegionalPreferenceEntryV3],
    *,
    code: str,
    label: str = "",
    pos_delta: float = 0.0,
    neg_delta: float = 0.0,
    confidence: float = 0.7,
    source: str = "behavior",
    now_ms: int = 0,
    normalize_upper: bool = False,
    long_term: bool = False,
) -> None:
    _ = label
    clean_code = (code or "").strip().upper() if normalize_upper else (code or "").strip().lower()
    clean_code = clean_code[:48]
    if not clean_code or clean_code in ("UNKNOWN", "unknown", "OTHER", "other"):
        return
    entry = target.get(clean_code) or RegionalPreferenceEntryV3()
    if entry.firstObservedAtMs == 0 and now_ms > 0:
        entry.firstObservedAtMs = now_ms
    entry.weight = round(_clamp(entry.weight + pos_delta - neg_delta, -5.0, 6.0), 3)
    if pos_delta > 0:
        entry.evidenceCount += 1
        entry.recentWeight = round(min(5.0, entry.recentWeight + pos_delta * 0.65), 3)
        if long_term:
            entry.longTermWeight = round(min(6.0, entry.longTermWeight + pos_delta * 0.5), 3)
    if neg_delta > 0:
        entry.negativeWeight = round(min(5.0, entry.negativeWeight + neg_delta), 3)
    entry.confidence = round(_clamp(max(entry.confidence, confidence), 0.1, 1.0), 3)
    if source and source not in entry.provenance:
        entry.provenance = [*entry.provenance, source][:12]
    entry.lastObservedAtMs = max(entry.lastObservedAtMs, now_ms)
    target[clean_code] = entry


def _merge_regional_map_from_llm(
    target: Dict[str, RegionalPreferenceEntryV3],
    llm_scores: Dict[str, float],
    *,
    now_ms: int,
    normalize_upper: bool = False,
) -> Dict[str, RegionalPreferenceEntryV3]:
    """Never invent regional affinities without prior observed behavioral evidence; only refine weights of existing or catalog-verified entries."""
    out = {k: v.model_copy(deep=True) for k, v in target.items()}
    for raw_k, raw_v in list(llm_scores.items())[:16]:
        ck = (raw_k or "").strip().upper() if normalize_upper else (raw_k or "").strip().lower()
        if not ck or ck not in out:
            continue
        try:
            fv = float(raw_v)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fv):
            continue
        fv = _clamp(fv, -3.0, 6.0)
        entry = out[ck]
        if entry.evidenceCount > 0:
            # Blend evidence-based deterministic weight with Gemini synthesis
            entry.weight = round(_clamp(entry.weight * 0.7 + fv * 0.3, -5.0, 6.0), 3)
            if "gemini_synthesis" not in entry.provenance:
                entry.provenance = [*entry.provenance, "gemini_synthesis"][:12]
            entry.lastObservedAtMs = max(entry.lastObservedAtMs, now_ms)
    return out


_SEMANTIC_DEDUPE_SIGNALS = {
    "REWATCH",
    "WATCH_COMPLETED",
    "SERIES_COMPLETED",
    "STORY_COMPLETED",
    "EPISODE_COMPLETED",
}


def _build_semantic_dedupe_key(
    ev: EiV3Event,
    cat_rec: Optional[CatalogRecordV3],
    base_target_key: str,
) -> Optional[str]:
    stype = ev.signalType.strip().upper()
    if stype not in _SEMANTIC_DEDUPE_SIGNALS:
        return None
    meta = ev.metadata if isinstance(ev.metadata, dict) else {}
    resolved_target = (
        (cat_rec.canonicalId or cat_rec.mediaKey)
        if cat_rec is not None
        else (
            str(meta.get("canonicalId") or meta.get("providerKey") or meta.get("compositeId") or base_target_key).strip()
        )
    )
    if not resolved_target:
        return None
    cycle_id = str(meta.get("cycleId") or meta.get("watchCycleId") or "").strip()
    season = ev.seasonNumber if ev.seasonNumber is not None else meta.get("seasonNumber")
    episode = ev.episodeNumber if ev.episodeNumber is not None else meta.get("episodeNumber")
    s_part = "" if season is None else str(season)
    e_part = "" if episode is None else str(episode)
    return f"{stype}|{resolved_target}|{cycle_id}|{s_part}|{e_part}"


def _is_legacy_unverified_rewatch(ev: EiV3Event) -> bool:
    meta = ev.metadata if isinstance(ev.metadata, dict) else {}
    if meta.get("isLegacyUnverified") is True:
        return True
    stype = ev.signalType.strip().upper()
    if "legacyRewatchCount" in meta and meta.get("legacyRewatchCount") not in (None, False, 0, ""):
        if stype == "REWATCH" or not str(meta.get("cycleId") or meta.get("watchCycleId") or "").strip():
            return True
    return False


def _collect_event_alias_metadata(events: List[EiV3Event]) -> Dict[str, Dict[str, Any]]:
    meta_by_key: Dict[str, Dict[str, Any]] = {}
    for ev in events:
        if ev.targetKey and isinstance(ev.metadata, dict) and ev.metadata:
            base_k = re.sub(r":s\d+:e\d+$", "", ev.targetKey, flags=re.IGNORECASE)
            meta_by_key.setdefault(ev.targetKey, ev.metadata)
            if base_k and base_k != ev.targetKey:
                meta_by_key.setdefault(base_k, ev.metadata)
    return meta_by_key


def apply_events_deterministic_v3(
    profile: UserUnderstandingProfileV3,
    events: List[EiV3Event],
    *,
    now_ms: Optional[int] = None,
    catalog_by_key: Optional[Dict[str, CatalogRecordV3]] = None,
) -> UserUnderstandingProfileV3:
    """Updates recent interests, regional origin affinities, session intent, and explicit/negative signals safely without double-counting."""
    cur_ms = now_ms or int(time.time() * 1000)
    updated = profile.model_copy(deep=True)
    if not events:
        return updated

    seen_ids = set(updated.processedEventIds)
    seen_semantic_keys = set(updated.processedSemanticKeys)
    new_events = [
        ev for ev in sorted(events, key=lambda e: e.createdAtMs)
        if not ev.eventId or ev.eventId not in seen_ids
    ]
    if not new_events:
        return updated

    resolved_catalog: Dict[str, CatalogRecordV3] = dict(catalog_by_key) if catalog_by_key is not None else {}
    if catalog_by_key is None:
        lookup_keys = [
            re.sub(r":s\d+:e\d+$", "", ev.targetKey, flags=re.IGNORECASE)
            for ev in new_events if ev.targetKey
        ]
        if lookup_keys:
            try:
                repo = get_ei_v3_repository()
                meta_by_key = _collect_event_alias_metadata(new_events)
                try:
                    resolved_catalog = repo.resolve_catalog_records_batch(
                        lookup_keys,
                        metadata_by_key=meta_by_key,
                    )
                except TypeError:
                    resolved_catalog = repo.resolve_catalog_records_batch(lookup_keys)
            except Exception:
                resolved_catalog = {}

    age_hours = max(0.0, (cur_ms - updated.updatedAtMs) / 3_600_000.0) if updated.updatedAtMs > 0 else 0.0
    if age_hours >= 6.0:
        recent_decay = math.pow(0.5, age_hours / (7.0 * 24.0))
        updated.recentInterests = _decay_map(updated.recentInterests, recent_decay)

    queries: List[str] = list(updated.sessionIntent.recentQueries)
    explored: List[str] = list(updated.sessionIntent.exploredMediaKeys)
    abandoned: List[str] = list(updated.sessionIntent.abandonedMediaKeys)
    evidence_refs: List[ProfileEvidenceV3] = list(updated.evidenceRefs)
    processed_ids: List[str] = list(updated.processedEventIds)
    processed_semantic_keys: List[str] = list(updated.processedSemanticKeys)
    session_id = updated.sessionIntent.sessionId

    _REGIONAL_ENGAGEMENT_SIGNALS = {
        "TITLE_LIKE",
        "EPISODE_LIKE",
        "WATCH_COMPLETED",
        "STORY_COMPLETED",
        "EPISODE_COMPLETED",
        "REWATCH",
        "MANUAL_WATCHED",
        "WATCHLIST_ADD",
        "REMINDER_SET",
        "MOVIE_DOWNLOAD",
        "DOWNLOAD_COMPLETED",
        "OFFLINE_PLAYBACK",
        "TITLE_SHARE",
        "COLLECTION_ADD",
    }

    for ev in new_events:
        if ev.eventId:
            processed_ids.append(ev.eventId)
            seen_ids.add(ev.eventId)

        stype = ev.signalType.strip().upper()
        if ev.sessionId:
            session_id = ev.sessionId
        meta = ev.metadata if isinstance(ev.metadata, dict) else {}
        base_target_key = re.sub(r":s\d+:e\d+$", "", ev.targetKey, flags=re.IGNORECASE) if ev.targetKey else ""
        cat_rec = (resolved_catalog.get(ev.targetKey) or resolved_catalog.get(base_target_key)) if ev.targetKey else None

        # Ignore legacy unverified rewatch counters in EI weight reinforcement
        if _is_legacy_unverified_rewatch(ev):
            continue

        # Cycle-scoped semantic deduplication prevents double-counting even if processedEventIds rolls over
        sem_key = _build_semantic_dedupe_key(ev, cat_rec, base_target_key)
        if sem_key is not None:
            if sem_key in seen_semantic_keys:
                continue
            processed_semantic_keys.append(sem_key)
            seen_semantic_keys.add(sem_key)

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

        # Informed-timestamp weighting: mid/late-playback reactions carry slightly stronger signal
        if (
            stype in ("TITLE_LIKE", "TITLE_DISLIKE", "EPISODE_LIKE", "EPISODE_DISLIKE")
            and ev.positionMs is not None
            and ev.durationMs is not None
            and ev.durationMs > 0
            and (ev.positionMs / ev.durationMs) >= 0.25
        ):
            if pos_w is not None:
                pos_w = round(pos_w * 1.15, 3)
            if neg_w is not None:
                neg_w = round(neg_w * 1.15, 3)

        # Ignore ultra-brief (<20s) buffered/paused ticks with zero watch progress so accidental opens don't skew taste
        watch_ms = ev.actualWatchDurationMs or 0
        if stype == "PLAYBACK_PAUSED" and watch_ms < 20_000:
            pos_w = None

        # Track selected audio/dub & subtitle tracks completely separately from original production language
        audio_track_raw = str(
            meta.get("audioTrackLanguage")
            or meta.get("selectedAudioLanguage")
            or meta.get("audioLanguage")
            or meta.get("dubLanguage")
            or ""
        ).strip()
        if audio_track_raw and stype in (
            "PLAYBACK_START",
            "PLAYBACK_RESUMED",
            "WATCH_PROGRESS",
            "WATCH_COMPLETED",
            "EPISODE_COMPLETED",
            "OFFLINE_PLAYBACK",
            "MOVIE_DOWNLOAD",
            "DOWNLOAD_COMPLETED",
        ):
            a_code, _ = normalize_language_value(audio_track_raw)
            a_key = a_code or _clean_key(audio_track_raw)
            if a_key:
                updated.audioTrackPreferences[a_key] = round(
                    min(5.0, updated.audioTrackPreferences.get(a_key, 0.0) + 0.35),
                    3,
                )

        sub_track_raw = str(
            meta.get("subtitleLanguage")
            or meta.get("selectedSubtitleLanguage")
            or meta.get("captionLanguage")
            or ""
        ).strip()
        if sub_track_raw and stype in (
            "PLAYBACK_START",
            "PLAYBACK_RESUMED",
            "WATCH_PROGRESS",
            "WATCH_COMPLETED",
            "EPISODE_COMPLETED",
            "OFFLINE_PLAYBACK",
        ):
            s_code, _ = normalize_language_value(sub_track_raw)
            s_key = s_code or _clean_key(sub_track_raw)
            if s_key:
                updated.subtitleLanguagePreferences[s_key] = round(
                    min(5.0, updated.subtitleLanguagePreferences.get(s_key, 0.0) + 0.3),
                    3,
                )

        if pos_w is not None:
            delta = pos_w * _clamp(ev.strength, 0.2, 2.5)
            merged_topics: List[str] = list(ev.topics[:8])
            if cat_rec is not None:
                for ct_field in (*cat_rec.genres[:4], *cat_rec.themes[:3]):
                    if ct_field and ct_field not in merged_topics:
                        merged_topics.append(ct_field)

            for topic in merged_topics[:10]:
                ct = _clean_key(topic)
                if not ct:
                    continue
                if stype in ("TITLE_LIKE", "EPISODE_LIKE"):
                    updated.explicitPreferences[ct] = round(
                        _clamp(updated.explicitPreferences.get(ct, 0.0) + delta, -5.0, 5.0),
                        3,
                    )
                else:
                    updated.recentInterests[ct] = round(
                        _clamp(updated.recentInterests.get(ct, 0.0) + delta * 0.65, 0.0, 5.0),
                        3,
                    )
                if stype in ("WATCH_COMPLETED", "STORY_COMPLETED", "REWATCH", "WATCHLIST_ADD", "TITLE_LIKE", "EPISODE_LIKE"):
                    updated.longTermInterests[ct] = round(
                        _clamp(updated.longTermInterests.get(ct, 0.0) + delta * 0.45, 0.0, 6.0),
                        3,
                    )

            if cat_rec is not None and stype in (
                "WATCH_COMPLETED",
                "STORY_COMPLETED",
                "EPISODE_COMPLETED",
                "REWATCH",
                "TITLE_LIKE",
                "EPISODE_LIKE",
                "WATCHLIST_ADD",
            ):
                for creator_name in (*cat_rec.directors[:2], *cat_rec.creators[:2]):
                    ck = _clean_key(creator_name).replace(" ", "_")
                    if ck:
                        updated.creatorAffinities[ck] = round(
                            _clamp(updated.creatorAffinities.get(ck, 0.0) + delta * 0.4, 0.0, 5.0),
                            3,
                        )
                if cat_rec.franchiseStem:
                    fk = _clean_key(cat_rec.franchiseStem).replace(" ", "_")
                    if fk:
                        updated.franchiseAffinities[fk] = round(
                            _clamp(updated.franchiseAffinities.get(fk, 0.0) + delta * 0.4, 0.0, 5.0),
                            3,
                        )

            # Browsing and playback starts can reflect the current feed's exposure bias.
            # Learn production origin from deliberate engagement or meaningful watch progress.
            if stype in _REGIONAL_ENGAGEMENT_SIGNALS or (stype == "WATCH_PROGRESS" and watch_ms >= 60_000):
                reg_weight = delta * (0.55 if stype in ("WATCH_COMPLETED", "STORY_COMPLETED", "EPISODE_COMPLETED", "REWATCH", "TITLE_LIKE", "EPISODE_LIKE") else 0.3)
                orig_code = ""
                orig_name = ""
                reg_conf = 0.7
                reg_source = "catalog_join"
                countries: List[str] = []
                clusters: List[str] = []

                if cat_rec is not None:
                    orig_code = cat_rec.originalLanguageCode
                    orig_name = cat_rec.originalLanguageName
                    countries = list(cat_rec.productionCountries)
                    clusters = list(cat_rec.cinemaIndustryClusters)
                    reg_conf = max(0.35, cat_rec.regionalOriginConfidence)
                    if not orig_code and cat_rec.language and not audio_track_raw:
                        c_code, c_name = normalize_language_value(cat_rec.language)
                        orig_code, orig_name = c_code, c_name
                        reg_conf = min(reg_conf or 0.55, 0.6)
                        reg_source = "catalog_legacy"

                if not orig_code and (meta.get("originalLanguageCode") or meta.get("originalLanguage")):
                    m_code, m_name = normalize_language_value(
                        meta.get("originalLanguageCode") or meta.get("originalLanguage")
                    )
                    orig_code, orig_name = m_code, m_name
                    reg_conf = max(reg_conf, 0.75)
                    reg_source = "event_original_lang"

                is_dub_flag = bool(meta.get("isDub") or meta.get("isDubbed"))
                if not orig_code and not is_dub_flag and not audio_track_raw and meta.get("language"):
                    # Ambiguous legacy field: map into legacy languagePreferences lightly, NOT high-confidence origin
                    amb_code, _ = normalize_language_value(meta.get("language"))
                    amb_key = amb_code or _clean_key(str(meta.get("language")))
                    if amb_key and stype in ("WATCH_COMPLETED", "PLAYBACK_START", "DOWNLOAD_COMPLETED"):
                        updated.languagePreferences[amb_key] = round(
                            min(4.0, updated.languagePreferences.get(amb_key, 0.0) + 0.3),
                            3,
                        )

                if orig_code:
                    _bump_regional_entry(
                        updated.originalLanguagePreferences,
                        code=orig_code,
                        label=orig_name or orig_code,
                        pos_delta=reg_weight * max(0.5, reg_conf),
                        confidence=reg_conf,
                        source=reg_source,
                        now_ms=ev.createdAtMs or cur_ms,
                    )
                    updated.languagePreferences[orig_code] = round(
                        min(5.0, updated.languagePreferences.get(orig_code, 0.0) + reg_weight * 0.5),
                        3,
                    )

                for pc in countries:
                    _bump_regional_entry(
                        updated.productionCountryPreferences,
                        code=pc,
                        label=pc,
                        pos_delta=reg_weight * max(0.5, reg_conf),
                        confidence=reg_conf,
                        source=reg_source,
                        now_ms=ev.createdAtMs or cur_ms,
                        normalize_upper=True,
                    )

                for cl in clusters:
                    _bump_regional_entry(
                        updated.cinemaIndustryPreferences,
                        code=cl,
                        label=cl.replace("_", " ").title(),
                        pos_delta=reg_weight * max(0.5, reg_conf),
                        confidence=reg_conf,
                        source=reg_source,
                        now_ms=ev.createdAtMs or cur_ms,
                        normalize_upper=True,
                    )

        elif neg_w is not None:
            delta = neg_w * _clamp(ev.strength, 0.2, 2.5)
            if stype in ("TITLE_DISLIKE", "MOVIE_HIDE", "RECOMMENDATION_DISMISSED") and ev.targetKey:
                updated.negativePreferences[f"title:{ev.targetKey}"] = round(min(5.0, delta), 3)
                if cat_rec is not None and cat_rec.canonicalId and cat_rec.canonicalId != ev.targetKey:
                    updated.negativePreferences[f"title:{cat_rec.canonicalId}"] = round(min(5.0, delta), 3)
            elif stype == "EPISODE_DISLIKE" and ev.targetKey:
                ep_key = (
                    f"{base_target_key}:s{ev.seasonNumber}:e{ev.episodeNumber}"
                    if ev.seasonNumber is not None and ev.episodeNumber is not None
                    else ev.targetKey
                )
                updated.negativePreferences[f"episode:{ep_key}"] = round(min(5.0, delta), 3)
            neg_topics = list(ev.topics[:6])
            if not neg_topics and cat_rec is not None:
                neg_topics = list(cat_rec.genres[:3])
            for topic in neg_topics[:6]:
                ct = _clean_key(topic)
                if ct:
                    updated.negativePreferences[ct] = round(min(4.0, updated.negativePreferences.get(ct, 0.0) + delta * 0.5), 3)

            if cat_rec is not None and stype in ("TITLE_DISLIKE", "MOVIE_HIDE", "EARLY_PLAYBACK_EXIT", "PLAYBACK_ABANDONED"):
                neg_reg = delta * 0.12
                if cat_rec.originalLanguageCode:
                    _bump_regional_entry(
                        updated.originalLanguagePreferences,
                        code=cat_rec.originalLanguageCode,
                        label=cat_rec.originalLanguageName or cat_rec.originalLanguageCode,
                        neg_delta=neg_reg,
                        confidence=cat_rec.regionalOriginConfidence or 0.6,
                        source="negative_feedback",
                        now_ms=ev.createdAtMs or cur_ms,
                    )
                for cl in cat_rec.cinemaIndustryClusters:
                    _bump_regional_entry(
                        updated.cinemaIndustryPreferences,
                        code=cl,
                        label=cl.replace("_", " ").title(),
                        neg_delta=neg_reg,
                        confidence=cat_rec.regionalOriginConfidence or 0.6,
                        source="negative_feedback",
                        now_ms=ev.createdAtMs or cur_ms,
                        normalize_upper=True,
                    )

        evidence_refs.append(
            ProfileEvidenceV3(
                eventId=ev.eventId,
                signalType=stype,
                summary=(
                    f"{cat_rec.title} ({cat_rec.originalLanguageCode or cat_rec.contentType})"
                    if cat_rec is not None
                    else (ev.searchQuery or ev.targetKey or stype)
                )[:180],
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
    updated.processedEventIds = processed_ids[-MAX_PROCESSED_EVENT_IDS:]
    updated.processedSemanticKeys = processed_semantic_keys[-MAX_SEMANTIC_DEDUPE_KEYS:]
    updated.updatedAtMs = cur_ms
    return updated


def apply_feedback_events_to_profile_v3(
    profile: UserUnderstandingProfileV3,
    events: List[FeedbackEventV3],
    *,
    catalog_by_key: Optional[Dict[str, CatalogRecordV3]] = None,
    now_ms: Optional[int] = None,
) -> Tuple[UserUnderstandingProfileV3, set[str], set[str]]:
    """Synchronously applies explicit reactions, dismiss, undo/clear, and unhide actions to profile.

    Returns (updated_profile, titles_to_prune, titles_unhidden).
    """
    cur_ms = now_ms or int(time.time() * 1000)
    updated = profile.model_copy(deep=True)
    titles_to_prune: set[str] = set()
    titles_unhidden: set[str] = set()
    cat_map = catalog_by_key or {}

    for ev in events:
        action = (ev.action or "").strip().lower()
        if action not in ("explicit_like", "explicit_dislike", "dismiss", "reaction_cleared", "unhide"):
            continue
        mk = (ev.mediaKey or "").strip()
        if not mk:
            continue
        cat_rec = cat_map.get(mk)
        keys = [mk]
        if cat_rec is not None and cat_rec.canonicalId and cat_rec.canonicalId != mk:
            keys.append(cat_rec.canonicalId)
        topics = list(ev.genres[:6]) + list(ev.themes[:4])
        if not topics and cat_rec is not None:
            topics = list(cat_rec.genres[:4]) + list(cat_rec.themes[:3])

        def _reverse_negative_attribution(target_keys: List[str]) -> None:
            deltas_to_reverse: Dict[str, float] = {}
            for k in target_keys:
                attr = updated.negativeGenreAttribution.pop(k, None)
                if isinstance(attr, dict):
                    for ct, delta in attr.items():
                        # Deduplicate alias keys sharing the same dislike attribution by taking max delta per topic.
                        val = max(0.0, float(delta))
                        if val > deltas_to_reverse.get(ct, 0.0):
                            deltas_to_reverse[ct] = val
            for ct, delta in deltas_to_reverse.items():
                if ct in updated.negativePreferences:
                    new_w = round(max(0.0, updated.negativePreferences[ct] - delta), 3)
                    if new_w <= 0.0:
                        updated.negativePreferences.pop(ct, None)
                    else:
                        updated.negativePreferences[ct] = new_w

        if action == "explicit_like":
            _reverse_negative_attribution(keys)
            for k in keys:
                updated.explicitPreferences[f"title:{k}"] = round(max(updated.explicitPreferences.get(f"title:{k}", 0.0), 1.6), 3)
                updated.negativePreferences.pop(f"title:{k}", None)
                titles_unhidden.add(k)
                titles_to_prune.discard(k)
            for t in topics[:8]:
                ct = _clean_key(t)
                if ct:
                    updated.explicitPreferences[ct] = round(_clamp(updated.explicitPreferences.get(ct, 0.0) + 0.65, -5.0, 5.0), 3)
        elif action == "explicit_dislike":
            already_attributed = any(k in updated.negativeGenreAttribution for k in keys)
            for k in keys:
                updated.negativePreferences[f"title:{k}"] = round(max(updated.negativePreferences.get(f"title:{k}", 0.0), 1.6), 3)
                updated.explicitPreferences.pop(f"title:{k}", None)
                titles_to_prune.add(k)
                titles_unhidden.discard(k)
            if not already_attributed:
                deltas: Dict[str, float] = {}
                for t in topics[:6]:
                    ct = _clean_key(t)
                    if ct:
                        prev_w = float(updated.negativePreferences.get(ct, 0.0))
                        new_w = round(min(4.0, prev_w + 0.4), 3)
                        updated.negativePreferences[ct] = new_w
                        added = round(max(0.0, new_w - prev_w), 3)
                        if added > 0.0:
                            deltas[ct] = round(deltas.get(ct, 0.0) + added, 3)
                if deltas:
                    for k in keys:
                        updated.negativeGenreAttribution[k] = dict(deltas)
        elif action == "dismiss":
            for k in keys:
                updated.negativePreferences[f"title:{k}"] = round(max(updated.negativePreferences.get(f"title:{k}", 0.0), 1.1), 3)
                titles_to_prune.add(k)
                titles_unhidden.discard(k)
        elif action == "reaction_cleared":
            _reverse_negative_attribution(keys)
            for k in keys:
                updated.explicitPreferences.pop(f"title:{k}", None)
                updated.negativePreferences.pop(f"title:{k}", None)
                titles_unhidden.add(k)
                titles_to_prune.discard(k)
        elif action == "unhide":
            _reverse_negative_attribution(keys)
            for k in keys:
                updated.negativePreferences.pop(f"title:{k}", None)
                titles_unhidden.add(k)
                titles_to_prune.discard(k)

    updated.dirty = True
    updated.updatedAtMs = cur_ms
    return updated, titles_to_prune, titles_unhidden


_CLOUD_SYNTH_BACKOFF_UNTIL: Dict[str, float] = {}
_CLOUD_SYNTH_BACKOFF_MAX_ENTRIES = 4096


def reset_cloud_synthesis_backoff_for_testing() -> None:
    _CLOUD_SYNTH_BACKOFF_UNTIL.clear()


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
    # Always revalidate durable profile state (and warm consent) so forced refreshes
    # and dirty cached profiles never act on deleted data from a sibling worker.
    try:
        durable_existing = repo.get_profile(scope_key, bypass_cache=True)
    except TypeError:
        durable_existing = repo.get_profile(scope_key)
    consent = repo.get_consent(scope_key)
    had_existing_profile = durable_existing is not None
    existing = (
        durable_existing
        if durable_existing is not None
        else UserUnderstandingProfileV3(
            scopeKey=scope_key,
            consentActive=consent.cloudPersonalizationConsent,
        )
    )
    base_profile = existing.model_copy(deep=True)
    if not consent.cloudPersonalizationConsent:
        existing.consentActive = False
        existing.dirty = False
        return existing, False

    gw = get_model_gateway()
    policy = gw.get_policy()
    now_ms = int(time.time() * 1000)
    age_sec = (now_ms - existing.lastSynthesizedAtMs) / 1000.0 if existing.lastSynthesizedAtMs > 0 else 1e9

    # Fast-path: avoid scanning up to 120 recent events when the durable profile is clean,
    # recently synthesized, has a consistent persisted watermark, and no forced cloud reconstruction was requested.
    def _is_clean_and_fresh(prof: UserUnderstandingProfileV3, age: float) -> bool:
        return (
            prof.lastSynthesizedAtMs > 0
            and not prof.dirty
            and prof.dirtySignalCount == 0
            and prof.lastSignalAtMs <= prof.lastSynthesizedAtMs
            and prof.updatedAtMs >= prof.lastSynthesizedAtMs
            and age < policy.userUnderstandingRefreshIntervalSec
        )

    if not force_cloud and _is_clean_and_fresh(existing, age_sec):
        return existing, False

    now_mono = time.monotonic()
    backoff_until = _CLOUD_SYNTH_BACKOFF_UNTIL.get(scope_key, 0.0)
    if not force_cloud and (policy.globalPaused or not policy.eiV3Enabled or backoff_until > now_mono):
        if (
            not existing.dirty
            and existing.dirtySignalCount == 0
            and existing.updatedAtMs > 0
            and existing.lastSignalAtMs <= existing.updatedAtMs
        ):
            return existing, False

    # Bypass the in-memory recent-events cache so synthesis always sees events
    # ingested on sibling workers up to the durable watermark before clearing dirty.
    try:
        recent_events = repo.list_recent_events(scope_key, limit=120, bypass_cache=True)
    except TypeError:
        recent_events = repo.list_recent_events(scope_key, limit=120)
    meta_by_key = _collect_event_alias_metadata(recent_events)
    lookup_keys = [ev.targetKey for ev in recent_events if ev.targetKey]
    try:
        catalog_by_key = repo.resolve_catalog_records_batch(lookup_keys, metadata_by_key=meta_by_key)
    except TypeError:
        catalog_by_key = repo.resolve_catalog_records_batch(lookup_keys)
    updated = apply_events_deterministic_v3(
        existing,
        recent_events[-40:] if recent_events else [],
        catalog_by_key=catalog_by_key,
    )
    has_deterministic_change = (
        updated.model_dump(exclude={"updatedAtMs"}) != existing.model_dump(exclude={"updatedAtMs"})
    )

    from ei.v3_repository import EiProfileDeletedError

    def _empty_deleted_profile() -> UserUnderstandingProfileV3:
        _CLOUD_SYNTH_BACKOFF_UNTIL.pop(scope_key, None)
        return UserUnderstandingProfileV3(
            scopeKey=scope_key,
            consentActive=consent.cloudPersonalizationConsent,
        )

    def _persist_synthesis_profile(
        prof: UserUnderstandingProfileV3,
        *,
        clear_dirty: bool,
    ) -> Tuple[Optional[UserUnderstandingProfileV3], bool]:
        try:
            saved_prof = repo.save_profile(
                scope_key,
                prof,
                base_profile=base_profile,
                base_existed=had_existing_profile,
                clear_dirty=clear_dirty,
                abort_if_deleted=True,
            )
            return saved_prof, False
        except EiProfileDeletedError:
            return None, True
        except TypeError:
            return repo.save_profile(scope_key, prof), False

    if policy.globalPaused or not policy.eiV3Enabled:
        if has_deterministic_change:
            saved, was_deleted = _persist_synthesis_profile(updated, clear_dirty=False)
            return (_empty_deleted_profile() if was_deleted or saved is None else saved), False
        return updated, False

    if not force_cloud and backoff_until > now_mono:
        if has_deterministic_change:
            saved, was_deleted = _persist_synthesis_profile(updated, clear_dirty=False)
            return (_empty_deleted_profile() if was_deleted or saved is None else saved), False
        return updated, False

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
        if has_deterministic_change:
            saved, was_deleted = _persist_synthesis_profile(updated, clear_dirty=False)
            return (_empty_deleted_profile() if was_deleted or saved is None else saved), False
        return updated, False

    eval_metrics = repo.get_evaluation_metrics(scope_key)

    def _signal_entry(ev: EiV3Event) -> Dict[str, Any]:
        rec = catalog_by_key.get(ev.targetKey) if ev.targetKey else None
        meta = ev.metadata if isinstance(ev.metadata, dict) else {}
        item: Dict[str, Any] = {
            "id": ev.eventId,
            "type": ev.signalType,
            "surface": ev.sourceSurface or ev.surfaceScope,
            "targetKey": ev.targetKey,
            "topics": ev.topics[:6],
            "watchMs": ev.actualWatchDurationMs,
            "posMs": ev.positionMs,
            "durMs": ev.durationMs,
            "strength": ev.strength,
        }
        if meta.get("audioTrackLanguage") or meta.get("audioLanguage"):
            item["selectedAudioLanguage"] = str(meta.get("audioTrackLanguage") or meta.get("audioLanguage"))[:32]
        if meta.get("subtitleLanguage"):
            item["selectedSubtitleLanguage"] = str(meta.get("subtitleLanguage"))[:32]
        if rec is not None:
            item["catalogContext"] = {
                "title": rec.title,
                "contentType": rec.contentType,
                "genres": rec.genres[:5],
                "themes": rec.themes[:4],
                "originalLanguageCode": rec.originalLanguageCode,
                "productionCountries": rec.productionCountries[:4],
                "cinemaIndustryClusters": rec.cinemaIndustryClusters[:4],
            }
        return item

    digest = {
        "surfaceMix": list({e.surfaceScope for e in recent_events}),
        "recentSearches": [
            {"q": e.searchQuery, "surface": e.surfaceScope, "filters": e.searchFilters, "ts": e.createdAtMs}
            for e in recent_events
            if e.searchQuery
        ][-15:],
        "recentSignals": [_signal_entry(e) for e in recent_events[-50:]],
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
            "originalLanguagePreferences": {
                k: v.weight for k, v in list(updated.originalLanguagePreferences.items())[:10]
            },
            "productionCountryPreferences": {
                k: v.weight for k, v in list(updated.productionCountryPreferences.items())[:10]
            },
            "cinemaIndustryPreferences": {
                k: v.weight for k, v in list(updated.cinemaIndustryPreferences.items())[:10]
            },
            "audioTrackPreferences": dict(list(updated.audioTrackPreferences.items())[:8]),
        },
    }

    task_name = "user_understanding" if mode == "deep" else "routine_extraction"
    priority = TaskPriority.USER_UNDERSTANDING if mode == "deep" else TaskPriority.CATALOGUE_BACKGROUND
    sys_inst = (
        "You are Laterbox's Cloud User Understanding Engine. Infer an evidence-grounded structured taste profile "
        "from the anonymized behavioural chronology and joined catalog metadata (zero PII). "
        "CRITICAL: Strictly separate original production language (originalLanguageCode / productionCountries / "
        "cinemaIndustryClusters like K_DRAMA, NOLLYWOOD, BOLLYWOOD, ANIME, HOLLYWOOD) from dubbed or selected audio tracks "
        "(selectedAudioLanguage). Never infer an English-original cinema preference just because the user selected an English dub track. "
        "Distinguish long-term tastes from recent emerging interests, casual exploration, strong viewing intent, and abandonment. "
        "A single search or quick abandonment must NOT create a strong long-term preference. Connect thematic patterns across genres, "
        "pacing, mood, storytelling style, creators, franchises, and verified regional origins. Return valid JSON with keys: "
        "summaryNarrative, explorationAppetite, confidence, longTermInterests, recentInterests, inferredPreferences, "
        "negativePreferences, storytellingStyles, pacingPreferences, moodPreferences, creatorAffinities, franchiseAffinities, "
        "languagePreferences, originalLanguagePreferences, productionCountryPreferences, cinemaIndustryPreferences, "
        "emergingInterests, sessionIntentLabel, sessionIntentClassification, sessionIntentConfidence."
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
                enforceWallClockDeadline=True,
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
            if parsed.originalLanguagePreferences:
                updated.originalLanguagePreferences = _merge_regional_map_from_llm(
                    updated.originalLanguagePreferences,
                    parsed.originalLanguagePreferences,
                    now_ms=now_ms,
                )
            if parsed.productionCountryPreferences:
                updated.productionCountryPreferences = _merge_regional_map_from_llm(
                    updated.productionCountryPreferences,
                    parsed.productionCountryPreferences,
                    now_ms=now_ms,
                    normalize_upper=True,
                )
            if parsed.cinemaIndustryPreferences:
                updated.cinemaIndustryPreferences = _merge_regional_map_from_llm(
                    updated.cinemaIndustryPreferences,
                    parsed.cinemaIndustryPreferences,
                    now_ms=now_ms,
                    normalize_upper=True,
                )

            emerging: List[EmergingInterestV3] = []
            for raw_em in parsed.emergingInterests[:12]:
                if isinstance(raw_em, dict) and str(raw_em.get("label") or "").strip():
                    strength = _coerce_emerging_interest_value(raw_em.get("strength"), 5.0)
                    confidence = _coerce_emerging_interest_value(raw_em.get("confidence"), 1.0)
                    emerging.append(
                        EmergingInterestV3(
                            label=str(raw_em["label"])[:96],
                            kind=str(raw_em.get("kind") or "theme")[:48],
                            strength=strength,
                            confidence=confidence,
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
            saved, was_deleted = _persist_synthesis_profile(updated, clear_dirty=True)
            if was_deleted or saved is None:
                return _empty_deleted_profile(), False
            _CLOUD_SYNTH_BACKOFF_UNTIL.pop(scope_key, None)
            return saved, True
    except GatewayError as exc:
        if exc.kind.value in ("QUOTA_EXHAUSTED", "BUDGET_EXCEEDED", "GATEWAY_PAUSED"):
            cooldown = 300.0
        elif exc.kind.value in ("CIRCUIT_OPEN", "RATE_LIMITED"):
            cooldown = 60.0
        else:
            cooldown = 30.0
        if len(_CLOUD_SYNTH_BACKOFF_UNTIL) >= _CLOUD_SYNTH_BACKOFF_MAX_ENTRIES:
            _CLOUD_SYNTH_BACKOFF_UNTIL.pop(next(iter(_CLOUD_SYNTH_BACKOFF_UNTIL)), None)
        _CLOUD_SYNTH_BACKOFF_UNTIL[scope_key] = time.monotonic() + cooldown
        logger.debug("Cloud v3 user understanding skipped (%s): %s (backoff %.0fs)", scope_key, exc.kind.value, cooldown)
    except Exception as exc:
        logger.debug("Cloud v3 user understanding fallback (%s): %s", scope_key, type(exc).__name__)

    saved, was_deleted = _persist_synthesis_profile(updated, clear_dirty=False)
    return (_empty_deleted_profile() if was_deleted or saved is None else saved), False
