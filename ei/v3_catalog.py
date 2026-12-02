"""Cloud Catalog Understanding Engine: sharded indexing, hybrid retrieval, and optional 256-dim Gemini embeddings."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ei.media_understanding import _infer_franchise_stem, _THEME_CUES, _TONE_CUES
from ei.v3_models import CatalogRecordV3, UserUnderstandingProfileV3
from ei.v3_repository import get_ei_v3_repository
from gateway import GatewayError, GatewayRequestOptions, TaskPriority, get_model_gateway

logger = logging.getLogger("laterbox_ei.v3_catalog")

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _slug(raw: str) -> str:
    return _NON_ALNUM_RE.sub("_", (raw or "").strip().lower()).strip("_")


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for va, vb in zip(a, b):
        dot += va * vb
        na += va * va
        nb += vb * vb
    denom = math.sqrt(na) * math.sqrt(nb)
    return (dot / denom) if denom > 1e-9 else 0.0


def _compute_record_version(rec: CatalogRecordV3) -> str:
    payload = {
        "title": rec.title.strip().lower(),
        "format": rec.format.strip().lower(),
        "synopsis": rec.synopsis[:600].strip(),
        "genres": sorted(g.lower() for g in rec.genres),
        "themes": sorted(t.lower() for t in rec.themes),
        "cast": sorted(c.lower() for c in rec.cast[:8]),
        "directors": sorted(d.lower() for d in rec.directors[:4]),
        "releaseDate": rec.releaseDate,
        "country": rec.country.lower(),
        "language": rec.language.lower(),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def normalize_subject_to_catalog_record(raw: Dict[str, Any], *, popularity_hint: float = 0.0) -> Optional[CatalogRecordV3]:
    """Converts an upstream MovieBox subject/detail dict into a normalized CatalogRecordV3."""
    if not isinstance(raw, dict):
        return None
    subject_id = str(raw.get("subjectId") or raw.get("id") or "").strip()
    title = str(raw.get("title") or raw.get("name") or "").strip()
    if not subject_id or not title:
        return None

    media_key = f"moviebox:{subject_id}"
    subject_type = raw.get("subjectType")
    raw_kind = str(raw.get("kind") or raw.get("mediaType") or "").strip().lower()
    if raw_kind in {"tv", "tv_series", "series"} or subject_type == 2:
        fmt = "tv_series"
    elif raw_kind in {"short_drama", "short"} or subject_type == 7:
        fmt = "short_drama"
    else:
        fmt = "movie"

    raw_genres = raw.get("genre") or raw.get("genres") or []
    if isinstance(raw_genres, str):
        genres = [g.strip() for g in raw_genres.split(",") if g.strip()][:12]
    elif isinstance(raw_genres, list):
        genres = [str(g).strip() for g in raw_genres if str(g).strip()][:12]
    else:
        genres = []

    synopsis = str(raw.get("description") or raw.get("synopsis") or "").strip()[:1600]
    blob = f"{title} {synopsis} {' '.join(genres)}".lower()
    themes = [t for t, cues in _THEME_CUES.items() if any(c in blob for c in cues)]
    tones = [t for t, cues in _TONE_CUES.items() if any(c in blob for c in cues)]
    keywords = list(dict.fromkeys([*themes, *tones, *[_slug(g) for g in genres]]))[:20]

    raw_cover = raw.get("cover")
    cover: Dict[str, Any] = raw_cover if isinstance(raw_cover, dict) else {}
    poster = str(
        cover.get("url")
        or raw.get("posterUrl")
        or raw.get("coverUrl")
        or raw.get("thumbnail")
        or ""
    ).strip()[:512]

    rating_raw = raw.get("imdbRatingValue") or raw.get("imdbRating") or raw.get("rating")
    imdb_rating: Optional[float] = None
    if rating_raw not in (None, ""):
        try:
            rval = float(rating_raw)
            if 0.0 <= rval <= 10.0:
                imdb_rating = rval
        except (TypeError, ValueError):
            pass

    raw_staff = raw.get("staffList")
    staff_list = raw_staff if isinstance(raw_staff, list) else []
    cast: List[str] = []
    directors: List[str] = []
    writers: List[str] = []
    for st in staff_list[:20]:
        if not isinstance(st, dict):
            continue
        name = str(st.get("name") or "").strip()
        if not name:
            continue
        role = str(st.get("staffType") or st.get("role") or "").strip().lower()
        if "director" in role and len(directors) < 6:
            directors.append(name[:80])
        elif "writer" in role and len(writers) < 6:
            writers.append(name[:80])
        elif len(cast) < 12:
            cast.append(name[:80])

    raw_cast = raw.get("cast")
    if not cast and isinstance(raw_cast, list):
        cast = [str(c).strip()[:80] for c in raw_cast if str(c).strip()][:12]

    runtime_min: Optional[int] = None
    dur_val = raw.get("duration") or raw.get("runtimeMinutes")
    if isinstance(dur_val, (int, float)) and dur_val > 0:
        # MovieBox duration is often seconds if > 600
        runtime_min = int(dur_val // 60) if dur_val > 600 else int(dur_val)

    rec = CatalogRecordV3(
        mediaKey=media_key,
        canonicalId=str(raw.get("canonicalId") or media_key)[:160],
        imdbId=str(raw.get("imdbId") or "").strip()[:32],
        tmdbId=str(raw.get("tmdbId") or "").strip()[:32],
        providerId="moviebox",
        titleId=subject_id,
        title=title[:240],
        originalTitle=str(raw.get("originalTitle") or "")[:240],
        synopsis=synopsis,
        genres=genres,
        themes=themes[:12],
        keywords=keywords,
        cast=cast,
        directors=directors,
        writers=writers,
        releaseDate=str(raw.get("releaseDate") or "")[:32],
        country=str(raw.get("countryName") or raw.get("country") or "")[:64],
        language=str(raw.get("language") or "")[:48],
        runtimeMinutes=runtime_min if runtime_min and runtime_min <= 2000 else None,
        format=fmt,
        franchiseStem=_infer_franchise_stem(title),
        posterUrl=poster,
        imdbRating=imdb_rating,
        popularityScore=float(raw.get("viewCount") or popularity_hint or (imdb_rating or 6.0)),
        available=True,
        updatedAtMs=int(time.time() * 1000),
    )
    rec.metadataVersion = _compute_record_version(rec)
    return rec


def extract_catalog_records_from_payload(payload: Any) -> List[CatalogRecordV3]:
    """Recursively extracts subject items from MovieBox /home, /movies, /tv-series, /search, or /detail payloads."""
    if not isinstance(payload, dict):
        return []
    found: Dict[str, CatalogRecordV3] = {}

    def _visit(node: Any, boost: float = 0.0) -> None:
        if isinstance(node, dict):
            if ("subjectId" in node or "id" in node) and ("title" in node or "name" in node):
                rec = normalize_subject_to_catalog_record(node, popularity_hint=boost)
                if rec is not None and rec.mediaKey not in found:
                    found[rec.mediaKey] = rec
            for key in ("items", "subjectList", "subjects", "operatingList", "banners", "sections", "results", "data", "recommendList"):
                child = node.get(key)
                if isinstance(child, (list, dict)):
                    _visit(child, boost=1.5 if key in ("banners", "operatingList") else boost)
        elif isinstance(node, list):
            for idx, item in enumerate(node[:120]):
                _visit(item, boost=max(0.0, boost - idx * 0.02))

    _visit(payload)
    return list(found.values())


def index_upstream_payload_safely(payload: Any, *, max_records: int = 80) -> int:
    """Non-blocking best-effort passive indexing helper; never raises on user-facing routes."""
    try:
        gw = get_model_gateway()
        policy = gw.get_policy()
        if not policy.eiV3Enabled or not policy.catalogIndexingEnabled:
            return 0
        records = extract_catalog_records_from_payload(payload)[:max_records]
        if not records:
            return 0
        return get_ei_v3_repository().upsert_catalog_records(records)
    except Exception as exc:
        logger.debug("Passive catalog indexing skipped: %s", type(exc).__name__)
        return 0


def build_catalog_embedding_text(rec: CatalogRecordV3) -> str:
    parts = [
        f"Title: {rec.title}",
        f"Format: {rec.format}",
        f"Genres: {', '.join(rec.genres)}" if rec.genres else "",
        f"Themes: {', '.join(rec.themes)}" if rec.themes else "",
        f"Country: {rec.country}" if rec.country else "",
        f"Cast: {', '.join(rec.cast[:6])}" if rec.cast else "",
        f"Directors: {', '.join(rec.directors[:3])}" if rec.directors else "",
        f"Synopsis: {rec.synopsis[:600]}" if rec.synopsis else "",
    ]
    return "\n".join(p for p in parts if p)


async def backfill_catalog_embeddings(*, max_items: int = 8) -> int:
    """Generates and caches 256-dim Gemini embeddings for unembedded catalog items within budget limits."""
    gw = get_model_gateway()
    policy = gw.get_policy()
    if policy.globalPaused or not policy.catalogIndexingEnabled or not policy.semanticRetrievalEnabled:
        return 0

    repo = get_ei_v3_repository()
    records = repo.list_all_catalog_records()
    need_emb = [
        r for r in records
        if r.embedding256 is None and (r.synopsis or r.genres or r.themes)
    ]
    need_emb.sort(key=lambda r: (r.popularityScore, len(r.synopsis)), reverse=True)
    batch = need_emb[:max_items]
    if not batch:
        return 0

    updated_records: List[CatalogRecordV3] = []
    for rec in batch:
        try:
            cache_key = gw.make_cache_key("cat_emb", {"k": rec.mediaKey, "v": rec.metadataVersion, "d": policy.embeddingDimensionality})
            res = await gw.embed_text(
                options=GatewayRequestOptions(
                    task="semantic_embedding",
                    priority=TaskPriority.CATALOGUE_BACKGROUND,
                    cacheKey=cache_key,
                    cacheTtlSec=3600.0,
                ),
                text=build_catalog_embedding_text(rec),
                output_dimensionality=policy.embeddingDimensionality,
            )
            if res.embeddingValues:
                copy_rec = rec.model_copy(deep=True)
                copy_rec.embedding256 = list(res.embeddingValues)
                copy_rec.embeddingModel = res.model
                copy_rec.updatedAtMs = int(time.time() * 1000)
                updated_records.append(copy_rec)
        except GatewayError as exc:
            logger.debug("Catalog embedding skipped (%s): %s", rec.mediaKey, exc.kind.value)
            break
        except Exception as exc:
            logger.debug("Catalog embedding error (%s): %s", rec.mediaKey, type(exc).__name__)
    if updated_records:
        repo.upsert_catalog_records(updated_records)
    return len(updated_records)


async def retrieve_candidates_for_user(
    profile: Optional[UserUnderstandingProfileV3],
    *,
    excluded_keys: Set[str],
    completed_keys: Set[str],
    query_hints: Sequence[str] = (),
    limit: int = 36,
    use_semantic_embeddings: bool = True,
) -> Tuple[List[CatalogRecordV3], bool]:
    """
    Retrieves relevant + exploratory catalog candidates from the sharded cloud index.
    Works reliably without embeddings via hybrid facet/keyword retrieval, and blends
    256-dim cosine similarity when embeddings and Gemini are available.
    Returns (candidates, used_embeddings).
    """
    repo = get_ei_v3_repository()
    all_records = repo.list_all_catalog_records()
    eligible = [
        r for r in all_records
        if r.mediaKey not in excluded_keys and r.canonicalId not in excluded_keys
    ]
    if not eligible:
        return [], False

    # Build positive/negative term maps from user profile and recent search queries
    pos_weights: Dict[str, float] = {}
    neg_weights: Dict[str, float] = {}
    if profile is not None:
        for src_map, mult in (
            (profile.longTermInterests, 1.0),
            (profile.recentInterests, 1.15),
            (profile.explicitPreferences, 1.35),
            (profile.inferredPreferences, 0.85),
            (profile.storytellingStyles, 0.9),
            (profile.moodPreferences, 0.85),
            (profile.franchiseAffinities, 0.8),
            (profile.creatorAffinities, 0.8),
            (profile.languagePreferences, 0.7),
        ):
            for k, v in src_map.items():
                sk = _slug(k)
                if sk:
                    pos_weights[sk] = pos_weights.get(sk, 0.0) + float(v) * mult
        for k, v in profile.negativePreferences.items():
            sk = _slug(k)
            if sk:
                neg_weights[sk] = neg_weights.get(sk, 0.0) + abs(float(v))

    query_tokens: Set[str] = set()
    for q in query_hints:
        for tok in _NON_ALNUM_RE.split((q or "").lower()):
            if len(tok) >= 3:
                query_tokens.add(tok)
    if profile is not None:
        for q in profile.sessionIntent.recentQueries[:6]:
            for tok in _NON_ALNUM_RE.split((q or "").lower()):
                if len(tok) >= 3:
                    query_tokens.add(tok)

    # Optional query/taste embedding vector
    user_vector: Optional[List[float]] = None
    gw = get_model_gateway()
    policy = gw.get_policy()
    has_embedded_items = any(r.embedding256 for r in eligible)
    if (
        use_semantic_embeddings
        and has_embedded_items
        and policy.semanticRetrievalEnabled
        and not policy.globalPaused
        and (pos_weights or query_tokens)
    ):
        top_pos = [k.replace("_", " ") for k, _ in sorted(pos_weights.items(), key=lambda kv: -kv[1])[:12]]
        emb_prompt = f"Preferred interests: {', '.join(top_pos)}. Queries: {', '.join(sorted(query_tokens)[:10])}."
        if profile and profile.summaryNarrative:
            emb_prompt = f"{profile.summaryNarrative[:280]}\n{emb_prompt}"
        try:
            cache_key = gw.make_cache_key("user_emb", {"p": emb_prompt[:300], "d": policy.embeddingDimensionality})
            emb_res = await gw.embed_text(
                options=GatewayRequestOptions(
                    task="semantic_embedding",
                    priority=TaskPriority.USER_FACING,
                    cacheKey=cache_key,
                    cacheTtlSec=600.0,
                ),
                text=emb_prompt,
                output_dimensionality=policy.embeddingDimensionality,
            )
            user_vector = emb_res.embeddingValues
        except Exception as exc:
            logger.debug("User query embedding fallback to lexical retrieval: %s", type(exc).__name__)

    scored: List[Tuple[float, CatalogRecordV3]] = []
    for rec in eligible:
        lexical = 0.0
        tags = {
            *(_slug(g) for g in rec.genres),
            *(_slug(t) for t in rec.themes),
            *(_slug(k) for k in rec.keywords),
            *(_slug(c) for c in rec.cast[:5]),
            *(_slug(d) for d in rec.directors[:3]),
            _slug(rec.franchiseStem),
            _slug(rec.language),
        }
        tags.discard("")
        for tag in tags:
            if tag in pos_weights:
                lexical += min(2.5, max(0.0, pos_weights[tag]))
            if tag in neg_weights:
                lexical -= min(3.0, neg_weights[tag])

        if query_tokens:
            text_blob = f"{rec.title} {rec.synopsis} {' '.join(rec.genres)} {' '.join(rec.themes)}".lower()
            matches = sum(1 for tok in query_tokens if tok in text_blob)
            lexical += min(3.0, matches * 0.9)

        rating_prior = ((rec.imdbRating or 6.5) - 6.0) * 0.25 + min(1.0, rec.popularityScore * 0.05)
        if rec.mediaKey in completed_keys or rec.canonicalId in completed_keys:
            # Demote already completed items while keeping non-completed candidates prioritized
            lexical -= 4.0

        sem_sim = 0.0
        if user_vector is not None and rec.embedding256 is not None:
            sem_sim = max(0.0, _cosine_similarity(user_vector, rec.embedding256))

        combined = (0.55 * lexical + 0.45 * (sem_sim * 5.0) + rating_prior) if user_vector is not None else (lexical + rating_prior)
        scored.append((combined, rec))

    scored.sort(key=lambda pair: pair[0], reverse=True)

    # Keep majority top-relevant + small diversity/exploration slice for Gemini reasoning
    primary_count = max(1, int(limit * 0.8))
    primary = [r for _, r in scored[:primary_count]]
    primary_keys = {r.mediaKey for r in primary}
    rest = [r for _, r in scored[primary_count:] if r.mediaKey not in primary_keys]
    explore: List[CatalogRecordV3] = []
    seen_genres: Set[str] = {g.lower() for r in primary[:5] for g in r.genres[:1]}
    for r in rest:
        g0 = r.genres[0].lower() if r.genres else ""
        if g0 and g0 not in seen_genres:
            explore.append(r)
            seen_genres.add(g0)
        if len(explore) >= (limit - len(primary)):
            break
    if len(primary) + len(explore) < limit:
        for r in rest:
            if r not in explore:
                explore.append(r)
            if len(primary) + len(explore) >= limit:
                break

    return (primary + explore)[:limit], user_vector is not None
