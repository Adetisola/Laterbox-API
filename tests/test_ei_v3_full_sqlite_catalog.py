"""Regression tests for full SQLite EI v3 scoring index, per-anchor retrieval,
deterministic regional language backfill, and expanded MovieBox regional sweep slices."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional

from ei import v3_catalog, v3_ingestion, v3_regional
from ei.repository import InMemoryEiRepository, set_ei_repository_for_testing
from ei.v3_models import (
    AdminCatalogSyncRequestV3,
    CatalogRecordV3,
    ProviderPresenceV3,
    RegionalPreferenceEntryV3,
    UserUnderstandingProfileV3,
)
from ei.v3_repository import EiV3Repository, reset_ei_v3_repository_for_testing
from gateway import GatewayRuntimeConfig, ModelGateway, reset_model_gateway_for_testing
from storage.sqlite_firestore import SqliteFirestoreClient
from tests.test_model_gateway import _MockAdapter


def _setup_sqlite_env(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", "false")
    v3_ingestion.reset_ingestion_state_for_testing()
    set_ei_repository_for_testing(InMemoryEiRepository())
    db = SqliteFirestoreClient(str(tmp_path / "ei_catalog_test.db"))
    repo = reset_ei_v3_repository_for_testing(EiV3Repository(db_override=db))
    pol = GatewayRuntimeConfig()
    gw = reset_model_gateway_for_testing(
        ModelGateway(adapter=_MockAdapter(), policy_loader=lambda: pol)
    )
    return db, repo, gw


def _make_rec(
    sid: str,
    title: str,
    *,
    content_type: str = "movie",
    genres: Optional[List[str]] = None,
    themes: Optional[List[str]] = None,
    country: str = "US",
    orig_lang: str = "en",
    clusters: Optional[List[str]] = None,
    popularity: float = 10.0,
    rating: float = 7.0,
    playable: bool = False,
) -> CatalogRecordV3:
    mk = f"moviebox:{sid}"
    cid = f"title:{content_type}:{sid}:2024"
    return CatalogRecordV3(
        canonicalId=cid,
        mediaKey=mk,
        providerId="moviebox",
        titleId=sid,
        title=title,
        normalizedTitle=title.lower(),
        contentType=content_type,
        format=content_type,
        releaseYear=2024,
        genres=genres or ["Action"],
        themes=themes or [],
        country=country,
        productionCountries=[country] if country else [],
        originalLanguageCode=orig_lang,
        originalLanguageName=orig_lang,
        cinemaIndustryClusters=clusters or [],
        popularityScore=popularity,
        imdbRating=rating,
        hydrationStatus="PARTIAL",
        available=True,
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId=sid,
                mediaKey=mk,
                catalogAvailable=True,
                providerAvailable=True,
                streamStatus="PLAYABLE" if playable else "UNKNOWN",
            )
        },
    )


def test_sqlite_scoring_index_bypasses_180_cap_and_hydrates_only_finalists(monkeypatch, tmp_path):
    db, repo, _ = _setup_sqlite_env(monkeypatch, tmp_path)

    # Insert 220 ultra-popular US Action movies + 30 lower-popularity South Korean Thriller dramas
    # (more than the legacy 180-record Firestore serving_pool cap).
    records: List[CatalogRecordV3] = []
    for i in range(220):
        records.append(
            _make_rec(
                f"us_{i}",
                f"Blockbuster Action {i}",
                content_type="movie",
                genres=["Action"],
                country="US",
                orig_lang="en",
                clusters=["HOLLYWOOD"],
                popularity=500.0 - i,
                rating=8.2,
            )
        )
    kr_genre_sets = [
        ["Thriller", "Mystery"],
        ["Drama", "Mystery"],
        ["Crime", "Thriller"],
        ["Sci-Fi", "Thriller"],
        ["Romance", "Drama"],
    ]
    for j in range(30):
        records.append(
            _make_rec(
                f"kr_{j}",
                f"Seoul Mystery Drama {j}",
                content_type="series",
                genres=kr_genre_sets[j % len(kr_genre_sets)],
                themes=["Revenge"],
                country="KR",
                orig_lang="ko",
                clusters=["K_DRAMA"],
                popularity=2.0 + (j * 0.05),
                rating=8.5,
                playable=(j < 5),
            )
        )
    assert repo.upsert_catalog_records(records) == 250

    # Cold-start a fresh repository pointing at the exact same SQLite DB
    cold_repo = reset_ei_v3_repository_for_testing(EiV3Repository(db_override=db))
    assert cold_repo.is_local_sqlite_backed() is True

    # Scoring index sees all 250 titles WITHOUT loading full Pydantic shards into RAM
    idx = cold_repo.get_catalog_scoring_index(include_unavailable=False)
    assert idx is not None
    assert len(idx) == 250
    assert len(cold_repo._catalog_shards) == 0

    profile = UserUnderstandingProfileV3(
        scopeKey="test_kr_fan",
        longTermInterests={"thriller": 1.5, "mystery": 1.4, "revenge": 1.2},
        originalLanguagePreferences={"ko": RegionalPreferenceEntryV3(weight=2.8, confidence=0.95)},
        productionCountryPreferences={"KR": RegionalPreferenceEntryV3(weight=2.2, confidence=0.95)},
        cinemaIndustryPreferences={"K_DRAMA": RegionalPreferenceEntryV3(weight=2.6, confidence=0.95)},
    )
    finalists, _ = asyncio.run(
        v3_catalog.retrieve_candidates_for_user(
            profile,
            limit=20,
            use_semantic_embeddings=False,
        )
    )
    assert len(finalists) == 20
    # Top recommendations must come from the 30 Korean dramas (would have been crowded out by 180-cap)
    kr_hits = [r for r in finalists if r.originalLanguageCode == "ko"]
    assert len(kr_hits) >= 15
    assert finalists[0].originalLanguageCode == "ko"
    # Full shards remain unloaded; only winning finalists were point-hydrated
    assert len(cold_repo._catalog_shards) == 0
    assert len(cold_repo._point_record_cache) <= 25


def test_dedicated_anchor_retrieval_finds_niche_matches_across_full_sqlite_index(monkeypatch, tmp_path):
    db, repo, _ = _setup_sqlite_env(monkeypatch, tmp_path)

    records: List[CatalogRecordV3] = [
        _make_rec(
            f"pop_{i}",
            f"Generic Comedy {i}",
            content_type="movie",
            genres=["Comedy", "Romance"],
            country="US",
            orig_lang="en",
            clusters=["HOLLYWOOD"],
            popularity=400.0 - i,
        )
        for i in range(210)
    ]
    anchor = _make_rec(
        "jp_anchor",
        "Cyber Tokyo Zero",
        content_type="series",
        genres=["Anime", "Sci-Fi", "Thriller"],
        themes=["Cyberpunk & AI"],
        country="JP",
        orig_lang="ja",
        clusters=["ANIME"],
        popularity=1.0,
        rating=8.7,
    )
    records.append(anchor)
    for k in range(6):
        records.append(
            _make_rec(
                f"jp_sim_{k}",
                f"Neon Mecha Protocol {k}",
                content_type="series",
                genres=["Anime", "Sci-Fi", "Thriller"],
                themes=["Cyberpunk & AI"],
                country="JP",
                orig_lang="ja",
                clusters=["ANIME"],
                popularity=1.0 + k * 0.1,
                rating=8.4,
            )
        )
    repo.upsert_catalog_records(records)
    cold_repo = reset_ei_v3_repository_for_testing(EiV3Repository(db_override=db))

    matches = v3_catalog.retrieve_similar_candidates_for_anchor(
        anchor,
        excluded_keys={"moviebox:jp_sim_0"},
        limit=10,
    )
    matched_ids = {m.titleId for m in matches}
    assert "jp_anchor" not in matched_ids
    assert "jp_sim_0" not in matched_ids
    assert {"jp_sim_1", "jp_sim_2", "jp_sim_3", "jp_sim_4", "jp_sim_5"}.issubset(matched_ids)
    assert len(cold_repo._catalog_shards) == 0


def test_deterministic_language_inference_and_zero_api_backfill(monkeypatch, tmp_path):
    _, repo, _ = _setup_sqlite_env(monkeypatch, tmp_path)

    # 1. Unambiguous single-language countries infer originalLanguageCode automatically
    kr = v3_regional.extract_regional_and_track_metadata(
        {"countryName": "South Korea"}, content_type="series", title="Moving"
    )
    assert kr["originalLanguageCode"] == "ko"
    assert "country_primary_language" in kr["regionalOriginSources"]

    # 2. Multilingual countries (IN, NG) must NOT falsely infer a single language
    in_rec = v3_regional.extract_regional_and_track_metadata(
        {"countryName": "India"}, content_type="movie", title="War 2"
    )
    assert in_rec["originalLanguageCode"] == ""
    ng_rec = v3_regional.extract_regional_and_track_metadata(
        {"countryName": "Nigeria"}, content_type="movie", title="King of Boys"
    )
    assert ng_rec["originalLanguageCode"] == ""
    assert "NOLLYWOOD" in ng_rec["cinemaIndustryClusters"]

    # 3. Unicode title script infers originalLanguageCode even without country
    hangul = v3_regional.extract_regional_and_track_metadata(
        {}, content_type="series", title="오징어 게임"
    )
    assert hangul["originalLanguageCode"] == "ko"
    assert "title_script" in hangul["regionalOriginSources"]

    # 4. Zero-API backfill upgrades legacy SQLite records missing language / ISO country code
    legacy_jp = _make_rec("leg_jp", "Attack on Titan", content_type="series", genres=["Anime"], country="JP", orig_lang="")
    legacy_sg = _make_rec("leg_sg", "CTRL", content_type="series", genres=["Drama"], country="Singapore", orig_lang="")
    legacy_sg.productionCountries = ["Singapore"]
    repo.upsert_catalog_records([legacy_jp, legacy_sg])

    updated_first = v3_ingestion.backfill_deterministic_regional_metadata()
    assert updated_first == 2
    reloaded_jp = repo.resolve_catalog_record("moviebox:leg_jp")
    reloaded_sg = repo.resolve_catalog_record("moviebox:leg_sg")
    assert reloaded_jp is not None and reloaded_jp.originalLanguageCode == "ja"
    assert reloaded_sg is not None and reloaded_sg.productionCountries == ["SG"]

    # Idempotent on second run
    assert v3_ingestion.backfill_deterministic_regional_metadata() == 0


def test_expanded_sweep_slices_pass_country_and_attach_default_country(monkeypatch, tmp_path):
    _, repo, _ = _setup_sqlite_env(monkeypatch, tmp_path)

    # Verify expanded regional slices exist and never pair country with Hottest
    regional_slices = [s for s in v3_ingestion.CATALOG_SWEEP_SLICES if s.get("country")]
    countries_covered = {s["country"] for s in regional_slices}
    assert {"South Korea", "Japan", "Nigeria", "India", "China", "Thailand"}.issubset(countries_covered)
    assert all(s["sort"] != "Hottest" for s in regional_slices)

    seen_calls: List[Dict[str, Any]] = []

    async def fake_filter(channel_id, page, per_page, sort, genre, country=None):
        seen_calls.append({"channel_id": channel_id, "page": page, "sort": sort, "genre": genre, "country": country})
        return {
            "has_more": False,
            "items": [
                {
                    "subjectId": "kr_sweep_1",
                    "title": "Seoul Heist",
                    "subjectType": 2,
                    "genre": "Thriller,Crime",
                    # Deliberately omit countryName to verify sweep slice default_country fallback
                }
            ],
        }

    res = asyncio.run(
        v3_ingestion.run_catalog_sync_cycle(
            AdminCatalogSyncRequestV3(
                categories=["series_south_korea"],
                maxPages=1,
                hydrateDetails=False,
                runEnrichment=False,
                runEmbeddings=False,
                verifyStreams=False,
            ),
            fetch_filter=fake_filter,
        )
    )
    assert res.ok is True
    assert len(seen_calls) == 1
    assert seen_calls[0]["country"] == "South Korea"
    rec = repo.resolve_catalog_record("moviebox:kr_sweep_1")
    assert rec is not None
    assert "KR" in rec.productionCountries
    assert rec.originalLanguageCode == "ko"
    assert "K_DRAMA" in rec.cinemaIndustryClusters


def test_every_catalog_sweep_slice_passes_api_filter_validation_and_400_skips_cleanly(monkeypatch, tmp_path):
    import api
    from fastapi import HTTPException

    for sl in v3_ingestion.CATALOG_SWEEP_SLICES:
        assert api._validate_sort(sl["sort"]) in {"ForYou", "Hottest", "Latest", "Rating"}
        if sl.get("genre") is not None:
            assert api._validate_genre(sl["genre"]) is not None
        if sl.get("country") is not None:
            assert api._validate_country(sl["country"]) is not None

    # Backward-compatible sort alias
    assert api._validate_sort("TopRated") == "Rating"

    # A deterministic HTTP 400 on one slice advances the cursor rather than wedging forever
    _, repo, _ = _setup_sqlite_env(monkeypatch, tmp_path)
    calls: List[str] = []

    async def flaky_filter(channel_id, page, per_page, sort, genre, country=None):
        calls.append(f"{channel_id}:{sort}:{genre}:{country}")
        if len(calls) == 1:
            raise HTTPException(status_code=400, detail="bad slice")
        return {
            "has_more": False,
            "items": [{"subjectId": "recovered_1", "title": "Recovered Title", "subjectType": 1, "countryName": "Japan"}],
        }

    res = asyncio.run(
        v3_ingestion.run_catalog_sync_cycle(
            AdminCatalogSyncRequestV3(
                categories=["movies_top_rated", "movies_newest"],
                maxPages=1,
                hydrateDetails=False,
                runEnrichment=False,
                runEmbeddings=False,
                verifyStreams=False,
            ),
            fetch_filter=flaky_filter,
        )
    )
    assert res.ok is True
    assert res.pagesProcessed == 1
    assert repo.resolve_catalog_record("moviebox:recovered_1") is not None


def test_shortlist_prefix_broadens_without_discarding_eligible_origins(monkeypatch, tmp_path):
    db, _, _ = _setup_sqlite_env(monkeypatch, tmp_path)
    try:
        records = [
            _make_rec(str(i), f"High demand title {i}", country="CN", orig_lang="zh",
                      popularity=85.0, playable=True)
            for i in range(12)
        ] + [
            _make_rec(str(i + 100), f"Other eligible title {i}", country="GB", orig_lang="en",
                      popularity=25.0, playable=True)
            for i in range(8)
        ]
        shortlist, _ = asyncio.run(v3_catalog.retrieve_candidates_for_user(
            None, records=records, limit=14, use_semantic_embeddings=False,
        ))
        assert len(shortlist) == 14
        assert sum(item.originalLanguageCode == "zh" for item in shortlist[:8]) <= 4
        assert any(item.originalLanguageCode == "zh" for item in shortlist[8:])
        assert len({item.canonicalId for item in shortlist}) == 14
    finally:
        db.close()
