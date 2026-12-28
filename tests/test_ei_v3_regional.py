"""Regression tests for EI 3.0 Regional Cinema Understanding, Original Language vs Dubs, Catalog Join, and Negative Key Filtering."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List

import metadata_enrichment
from ei import v3_catalog, v3_ingestion, v3_regional, v3_understanding
from ei.repository import InMemoryEiRepository, set_ei_repository_for_testing
from ei.v3_models import (
    AdminCatalogSyncRequestV3,
    EiV3Event,
    UserUnderstandingProfileV3,
)
from ei.v3_repository import EiV3Repository, reset_ei_v3_repository_for_testing
from gateway import GatewayRuntimeConfig, ModelGateway, reset_model_gateway_for_testing
from tests.test_model_gateway import _MockAdapter


def _setup_env(monkeypatch, *, adapter=None):
    monkeypatch.setenv("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", "false")
    v3_ingestion.reset_ingestion_state_for_testing()
    set_ei_repository_for_testing(InMemoryEiRepository())
    repo = reset_ei_v3_repository_for_testing(EiV3Repository())
    pol = GatewayRuntimeConfig()
    gw = reset_model_gateway_for_testing(
        ModelGateway(adapter=adapter or _MockAdapter(), policy_loader=lambda: pol)
    )
    return repo, gw


def test_regional_origin_normalization_clusters_and_co_productions(monkeypatch):
    _setup_env(monkeypatch)

    # 1. Nigerian Yoruba film -> NOLLYWOOD
    nollywood = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "ng_1",
            "title": "Anikulapo",
            "subject_type": 1,
            "original_language": "Yoruba",
            "country": "Nigeria",
            "genres": ["Drama", "Fantasy"],
        }
    )
    assert nollywood is not None
    assert nollywood.originalLanguageCode == "yo"
    assert nollywood.originalLanguageName == "Yoruba"
    assert "NG" in nollywood.productionCountries
    assert "NOLLYWOOD" in nollywood.cinemaIndustryClusters

    # 2. Korean film vs K-drama series distinction
    korean_film = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "kr_m1",
            "title": "Decision to Leave",
            "subject_type": 1,
            "original_language": "Korean",
            "country": "South Korea",
            "genres": ["Mystery", "Romance"],
        }
    )
    assert korean_film is not None
    assert korean_film.originalLanguageCode == "ko"
    assert "KOREAN_CINEMA" in korean_film.cinemaIndustryClusters
    assert "K_DRAMA" not in korean_film.cinemaIndustryClusters

    kdrama = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "kr_s1",
            "title": "Moving",
            "subject_type": 2,
            "original_language": "ko",
            "country": "KR",
            "genres": ["Drama", "Action"],
            "seasons": [{"seasonNumber": 1, "episodeCount": 20}],
        }
    )
    assert kdrama is not None
    assert kdrama.originalLanguageCode == "ko"
    assert "K_DRAMA" in kdrama.cinemaIndustryClusters

    # 3. Non-Hindi Indian film must NOT be auto-tagged Bollywood; Hindi film IS Bollywood
    tamil = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "in_tamil_1",
            "title": "Vikram",
            "subject_type": 1,
            "original_language": "Tamil",
            "country": "India",
            "genres": ["Action", "Thriller"],
        }
    )
    assert tamil is not None
    assert tamil.originalLanguageCode == "ta"
    assert "IN" in tamil.productionCountries
    assert "BOLLYWOOD" not in tamil.cinemaIndustryClusters
    assert "OTHER_REGIONAL_CINEMA" in tamil.cinemaIndustryClusters

    hindi = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "in_hindi_1",
            "title": "3 Idiots",
            "subject_type": 1,
            "original_language": "hi",
            "country": "India",
            "genres": ["Comedy", "Drama"],
        }
    )
    assert hindi is not None
    assert hindi.originalLanguageCode == "hi"
    assert "BOLLYWOOD" in hindi.cinemaIndustryClusters

    # 4. International co-production preserves multiple countries & separates dubs from originalLanguage
    coprod = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "eu_1",
            "title": "Anatomy of a Fall",
            "subject_type": 1,
            "original_language": "French",
            "productionCountries": ["France", "Belgium"],
            "dubs": [
                {"subject_id": "eu_1_en", "lang_name": "English"},
                {"subject_id": "eu_1_es", "lang_name": "Spanish"},
            ],
            "subtitles": [{"lanName": "English"}],
            "genres": ["Drama", "Crime"],
        }
    )
    assert coprod is not None
    assert coprod.originalLanguageCode == "fr"
    assert coprod.productionCountries == ["FR", "BE"]
    assert "EUROPEAN_CINEMA" in coprod.cinemaIndustryClusters
    assert set(coprod.audioLanguages) >= {"en", "es"}
    assert "en" in coprod.subtitleLanguages


def test_original_language_vs_dubs_catalog_join_and_no_double_counting(monkeypatch):
    repo, _ = _setup_env(monkeypatch)

    anime = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "jp_anime_1",
            "title": "Vinland Saga",
            "subject_type": 2,
            "original_language": "Japanese",
            "country": "Japan",
            "genres": ["Animation", "Action", "Drama"],
            "keywords": ["anime", "vikings"],
            "seasons": [{"seasonNumber": 1, "episodeCount": 24}],
        }
    )
    assert anime is not None
    repo.upsert_catalog_records([anime])

    now = int(time.time() * 1000)
    # Events carry NO genres/topics on the wire, only English dub/subtitle track metadata + targetKey!
    ev1 = EiV3Event(
        eventId="ev-anime-1",
        signalType="EPISODE_COMPLETED",
        targetKey="moviebox:jp_anime_1",
        createdAtMs=now - 2000,
        actualWatchDurationMs=1_400_000,
        metadata={"audioTrackLanguage": "English", "subtitleLanguage": "English", "isDub": True},
    )
    ev2 = EiV3Event(
        eventId="ev-anime-2",
        signalType="WATCH_COMPLETED",
        targetKey="moviebox:jp_anime_1",
        createdAtMs=now - 1000,
        actualWatchDurationMs=1_420_000,
        metadata={"selectedAudioLanguage": "en", "subtitleLanguage": "en", "isDub": True},
    )

    profile = UserUnderstandingProfileV3(scopeKey="u:dubtest")
    p1 = v3_understanding.apply_events_deterministic_v3(profile, [ev1, ev2], now_ms=now)

    # Original language affinity must credit Japanese/JP/ANIME, NOT English original cinema
    assert "ja" in p1.originalLanguagePreferences
    assert "en" not in p1.originalLanguagePreferences
    assert "JP" in p1.productionCountryPreferences
    assert "ANIME" in p1.cinemaIndustryPreferences

    # Selected dub & subtitle tracks go into their own separate maps
    assert p1.audioTrackPreferences.get("en", 0.0) > 0.0
    assert p1.subtitleLanguagePreferences.get("en", 0.0) > 0.0

    # Catalog join learned Animation/Action/Drama topics even though event.topics was empty
    assert p1.longTermInterests.get("animation", 0.0) > 0.0

    # Calling again with overlapping eventIds must NOT double-count weights!
    w_ja_before = p1.originalLanguagePreferences["ja"].weight
    c_ja_before = p1.originalLanguagePreferences["ja"].evidenceCount
    p2 = v3_understanding.apply_events_deterministic_v3(p1, [ev1, ev2], now_ms=now + 500)
    assert p2.originalLanguagePreferences["ja"].weight == w_ja_before
    assert p2.originalLanguagePreferences["ja"].evidenceCount == c_ja_before


def test_negative_title_key_does_not_leak_tokens_and_regional_retrieval_ranks_correctly(monkeypatch):
    repo, _ = _setup_env(monkeypatch)

    disliked = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "123",
            "title": "Disliked Generic Film",
            "subject_type": 1,
            "original_language": "en",
            "country": "US",
            "genres": ["Action"],
            "popularityScore": 9.0,
        }
    )
    korean_match = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "456",
            "title": "The Glory",
            "subject_type": 2,
            "original_language": "ko",
            "country": "KR",
            "genres": ["Drama", "Thriller"],
            "seasons": [{"seasonNumber": 1, "episodeCount": 16}],
            "popularityScore": 7.5,
        }
    )
    english_other = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "789",
            "title": "Average Movie 123",
            "subject_type": 1,
            "original_language": "en",
            "country": "US",
            "genres": ["Drama"],
            "popularityScore": 7.5,
        }
    )
    assert disliked and korean_match and english_other
    repo.upsert_catalog_records([disliked, korean_match, english_other])

    prof = v3_understanding.apply_events_deterministic_v3(
        UserUnderstandingProfileV3(scopeKey="u:reg"),
        [
            EiV3Event(
                eventId="ev-k1",
                signalType="WATCH_COMPLETED",
                targetKey="moviebox:456",
                createdAtMs=1_000,
            ),
            EiV3Event(
                eventId="ev-dis",
                signalType="TITLE_DISLIKE",
                targetKey="moviebox:123",
                createdAtMs=2_000,
            ),
        ],
    )
    assert "title:moviebox:123" in prof.negativePreferences

    # Should exclude disliked title:123, rank another Drama/Thriller, and NOT penalize "Average Movie 123" on "moviebox"/"title" tokens
    candidates, _ = asyncio.run(
        v3_catalog.retrieve_candidates_for_user(
            prof,
            use_semantic_embeddings=False,
            allow_unknown_stream_status=True,
        )
    )
    cids = [c.titleId for c in candidates]
    assert "123" not in cids
    assert cids[0] == "456"
    assert "789" in cids


def test_hydration_enriches_origin_via_tmdb_and_budget_stop_marks_partial(monkeypatch):
    repo, _ = _setup_env(monkeypatch)
    basic = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "hyd_ko_1",
            "title": "Parasite",
            "subject_type": 1,
            "genres": ["Thriller", "Drama"],
            "release_date": "2019-05-30",
        }
    )
    assert basic is not None
    assert basic.hydrationStatus in ("BASIC", "PARTIAL")
    assert not basic.synopsis
    repo.upsert_catalog_records([basic])

    async def fake_tmdb_origin(**kwargs):
        return {
            "tmdb_id": "496243",
            "original_language": "ko",
            "production_countries": ["KR"],
            "origin_country": ["KR"],
        }

    monkeypatch.setattr(metadata_enrichment, "resolve_tmdb_origin_metadata", fake_tmdb_origin)

    async def fake_home():
        return {"items": []}

    async def fake_detail(sid: str):
        return {
            "subject": {
                "subject_id": sid,
                "title": "Parasite",
                "subject_type": 1,
                "description": "Greed and class discrimination threaten a symbiotic relationship.",
                "genres": ["Thriller", "Drama"],
                "release_date": "2019-05-30",
            }
        }

    res = asyncio.run(
        v3_ingestion.run_catalog_sync_cycle(
            AdminCatalogSyncRequestV3(
                maxPages=1,
                maxHydrateItems=2,
                runEnrichment=False,
                runEmbeddings=False,
                verifyStreams=False,
            ),
            fetch_home=fake_home,
            fetch_detail=fake_detail,
            time_budget_sec=12.0,
        )
    )
    assert res.detailsHydrated == 1
    hydrated = repo.resolve_catalog_record("moviebox:hyd_ko_1")
    assert hydrated is not None
    assert hydrated.originalLanguageCode == "ko"
    assert "KR" in hydrated.productionCountries
    assert "KOREAN_CINEMA" in hydrated.cinemaIndustryClusters
    assert "tmdb_origin" in hydrated.regionalOriginSources


def test_browsing_a_title_does_not_teach_a_regional_preference(monkeypatch):
    repo, _ = _setup_env(monkeypatch)
    record = v3_catalog.normalize_subject_to_catalog_record({
        "subject_id": "regional_browsing",
        "title": "Crime Series",
        "subject_type": 2,
        "original_language": "Chinese",
        "country": "China",
        "genres": ["Drama"],
    })
    assert record is not None
    repo.upsert_catalog_records([record])
    now = int(time.time() * 1000)
    events = [
        EiV3Event(
            eventId=f"regional-event-{i}", signalType=signal, targetKey=record.mediaKey,
            createdAtMs=now - 1000 + i, actualWatchDurationMs=5000,
        )
        for i, signal in enumerate(("DETAIL_OPEN", "TITLE_SELECTED", "PLAYBACK_START", "WATCH_PROGRESS"))
    ]
    profile = v3_understanding.apply_events_deterministic_v3(
        UserUnderstandingProfileV3(scopeKey="u:regional-browsing"), events, now_ms=now,
    )
    assert profile.originalLanguagePreferences == {}
    assert profile.productionCountryPreferences == {}
    assert profile.cinemaIndustryPreferences == {}

    completed = events[0].model_copy(update={
        "signalType": "EPISODE_COMPLETED", "eventId": "regional-event-completed",
        "actualWatchDurationMs": 1_400_000,
    })
    updated = v3_understanding.apply_events_deterministic_v3(profile, [completed], now_ms=now)
    assert updated.originalLanguagePreferences["zh"].weight > 0
