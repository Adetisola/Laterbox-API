"""Targeted tests for Specialist 3A fixes (catalogue countries/sort fallback, remote config rail ID,
episode fields on HomepageRailItemV3, Tonight's Three prompt gating, serving pool diversity,
EI relevance/diversity scoring, reason validation across all surfaces, feedback consent defense-in-depth,
and feedback reversal + snapshot invalidation).
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List

from fastapi.testclient import TestClient
import pytest

pytestmark = pytest.mark.usefixtures("passive_index_enabled")

import api
from config.models import ALLOWLISTED_RAIL_IDS
from ei import v3_catalog, v3_composer, v3_understanding
from ei.repository import InMemoryEiRepository, set_ei_repository_for_testing
from ei.v3_models import (
    CatalogRecordV3,
    CatalogShardV3,
    ComposeRequestV3,
    ConsentUpdateRequestV3,
    FeedbackEventV3,
    HomepageCompositionV3,
    HomepageRailItemV3,
    HomepageRailV3,
    ProviderPresenceV3,
    RegionalPreferenceEntryV3,
    UserUnderstandingProfileV3,
)
from ei.v3_repository import EiV3Repository, reset_ei_v3_repository_for_testing
from gateway import ModelGateway, reset_model_gateway_for_testing
from tests.test_ei_v3_storage_concurrency_security import _MemFirestore
from tests.test_model_gateway import _MockAdapter


def _setup_env(monkeypatch, *, adapter=None, db=None):
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "1")
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-api-key")
    monkeypatch.setenv("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", "false")
    set_ei_repository_for_testing(InMemoryEiRepository())
    repo_v3 = reset_ei_v3_repository_for_testing(EiV3Repository(prefix="s3a", db_override=db))
    v3_composer._NON_PERS_CACHE.clear()
    gw = reset_model_gateway_for_testing(ModelGateway(adapter=adapter or _MockAdapter()))
    headers = {"X-API-Key": "test-api-key", "X-Laterbox-Install-Id": "inst-s3a-1"}
    return repo_v3, gw, headers


def test_china_and_thailand_accepted_and_hottest_falls_back_to_foryou(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        eng = api.MovieBoxEngine.get_instance()
        captured_posts: List[Dict[str, Any]] = []

        class _Resp:
            def __init__(self, payload):
                self.status_code = 200
                self._payload = payload

            def json(self):
                return self._payload

        class _Sess:
            def post(self, url, headers=None, json=None, timeout=None):
                captured_posts.append(dict(json or {}))
                return _Resp({"data": {"pager": {"totalCount": 0}, "items": []}})

        monkeypatch.setattr(eng, "_create_session", lambda: _Sess())
        eng.reset_session()
        client = TestClient(api.app)

        assert "China" in api.VERIFIED_CATALOGUE_COUNTRIES
        assert "Thailand" in api.VERIFIED_CATALOGUE_COUNTRIES

        r_china = client.get("/movies?sort=POPULAR&country=China")
        assert r_china.status_code == 200
        assert r_china.json()["filters_applied"]["country"] == "China"
        assert r_china.json()["filters_applied"]["sort"] == "ForYou"
        assert captured_posts[-1]["country"] == "China"
        assert captured_posts[-1]["sort"] == "ForYou"

        r_thailand = client.get("/tv-series?sort=POPULAR&country=Thailand")
        assert r_thailand.status_code == 200
        assert r_thailand.json()["filters_applied"]["country"] == "Thailand"
        assert r_thailand.json()["filters_applied"]["sort"] == "ForYou"
        assert captured_posts[-1]["country"] == "Thailand"
        assert captured_posts[-1]["sort"] == "ForYou"

        # Without country and not Western, Hottest stays Hottest
        r_plain = client.get("/movies?sort=POPULAR&genre=Drama")
        assert r_plain.status_code == 200
        assert captured_posts[-1]["sort"] == "Hottest"
    finally:
        api.MovieBoxEngine.reset_instance()


def test_new_episodes_rail_id_and_episode_fields_round_trip():
    assert "new_episodes" in ALLOWLISTED_RAIL_IDS

    item = HomepageRailItemV3(
        mediaKey="moviebox:series_1",
        title="Severance",
        kind="series",
        seasonNumber=2,
        episodeNumber=5,
        episodeId="ep_205",
        episodeTitle="Trojan's Horse",
        airDate="2025-02-14",
    )
    dumped = item.model_dump(mode="json")
    restored = HomepageRailItemV3.model_validate(dumped)
    assert restored.seasonNumber == 2
    assert restored.episodeNumber == 5
    assert restored.episodeId == "ep_205"
    assert restored.episodeTitle == "Trojan's Horse"
    assert restored.airDate == "2025-02-14"

    plain = HomepageRailItemV3(mediaKey="moviebox:m_1", title="Arrival")
    assert plain.seasonNumber is None
    assert plain.episodeNumber is None
    assert plain.episodeId is None
    assert plain.episodeTitle is None
    assert plain.airDate is None


def test_tonights_three_prompt_gated_off_by_default_and_opt_in_works(monkeypatch):
    captured_prompts: List[Dict[str, Any]] = []
    adapter = _MockAdapter()

    async def gen_handler(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        sys_txt = json.dumps(payload.get("system_instruction", {}))
        captured_prompts.append(payload)
        if "User Understanding" in sys_txt:
            return {
                "candidates": [{"content": {"parts": [{"text": json.dumps({
                    "summaryNarrative": "Sci-fi fan.",
                    "longTermInterests": {"sci-fi": 2.0},
                })}]}}],
            }
        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps({
                "rails": [
                    {
                        "id": "picked_for_you",
                        "title": "Picked For You",
                        "strategy": "picked_for_you",
                        "reasoning": "Sci-fi matches for your profile.",
                        "mediaKeys": ["moviebox:g1", "moviebox:g2", "moviebox:g3"],
                    }
                ],
                "surpriseMediaKey": "moviebox:g4",
                "surpriseReason": "An inventive sci-fi drama to explore.",
                "nextBestWatchKey": "moviebox:g1",
                "nextBestWatchReason": "Strong sci-fi match.",
                "tonightsThreeKeys": ["moviebox:g1", "moviebox:g2", "moviebox:g3"],
                "tonightsThreeReasons": ["Pick 1", "Pick 2", "Pick 3"],
                "tonightsBackupKeys": ["moviebox:g4", "moviebox:g5", "moviebox:g6"],
            })}]}}],
        }

    adapter.gen_handler = gen_handler
    repo_v3, _, headers = _setup_env(monkeypatch, adapter=adapter)
    client = TestClient(api.app)

    recs = [
        CatalogRecordV3(
            mediaKey=f"moviebox:g{i}",
            title=f"SciFi Title {i}",
            genres=["Sci-Fi", "Drama"] if i % 2 == 0 else ["Sci-Fi", "Thriller"],
            imdbRating=8.0,
            popularityScore=50.0 + i,
        )
        for i in range(1, 8)
    ]
    repo_v3.upsert_catalog_records(recs)

    # Non-personalized default omits NBW/Tonight's Three
    np_default = client.post("/ei/v3/compose", headers=headers, json={"refresh": True})
    assert np_default.status_code == 200
    np_comp = np_default.json()["composition"]
    assert np_comp["nextBestWatch"] is None
    assert np_comp["tonightsThree"] == []
    assert np_comp["tonightsBackups"] == []

    # Personalized default omits NBW/Tonight's Three from Gemini system prompt AND schema AND output
    client.post("/ei/v3/consent", headers=headers, json={"cloudPersonalizationConsent": True})
    scope_key = client.get("/ei/v3/consent", headers=headers).json()["scopeKey"]
    repo_v3.save_profile(
        scope_key,
        UserUnderstandingProfileV3(scopeKey=scope_key, profileVersion=1, dirty=False, longTermInterests={"sci-fi": 2.0}),
    )

    p_default = client.post("/ei/v3/compose", headers=headers, json={"refresh": True})
    assert p_default.status_code == 200
    p_comp = p_default.json()["composition"]
    assert p_comp["nextBestWatch"] is None
    assert p_comp["tonightsThree"] == []
    assert p_comp["tonightsBackups"] == []

    assert captured_prompts
    default_sys = json.dumps(captured_prompts[-1].get("system_instruction", {}))
    default_schema = json.dumps(captured_prompts[-1].get("generationConfig", {}))
    assert "tonightsThreeKeys" not in default_sys
    assert "nextBestWatchKey" not in default_sys
    assert "tonightsThreeKeys" not in default_schema
    assert "nextBestWatchKey" not in default_schema

    # Explicit opt-in includes fields in prompt & schema and populates response
    captured_prompts.clear()
    p_optin = client.post(
        "/ei/v3/compose",
        headers=headers,
        json={"refresh": True, "includeTonightsThree": True},
    )
    assert p_optin.status_code == 200
    optin_comp = p_optin.json()["composition"]
    assert optin_comp["nextBestWatch"] is not None
    assert len(optin_comp["tonightsThree"]) == 3
    assert len(optin_comp["tonightsBackups"]) == 3
    optin_sys = json.dumps(captured_prompts[-1].get("system_instruction", {}))
    assert "tonightsThreeKeys" in optin_sys
    assert "nextBestWatchKey" in optin_sys


def test_serving_pool_preserves_genre_country_and_kind_diversity():
    records: Dict[str, CatalogRecordV3] = {}
    # 200 ultra-popular US Action movies (would monopolize top-180 under old sort)
    for i in range(200):
        rec = CatalogRecordV3(
            mediaKey=f"moviebox:us_{i}",
            title=f"US Action {i}",
            format="movie",
            genres=["Action"],
            productionCountries=["US"],
            country="United States",
            hydrationStatus="COMPLETE",
            popularityScore=1000.0 - i,
            imdbRating=7.5,
        )
        records[rec.canonicalId] = rec
    # 10 niche lower-popularity Korean/Thai/Nigerian series across different genres
    niche_specs = [
        ("KR", "ko", "Thriller", "series"),
        ("TH", "th", "Horror", "series"),
        ("CN", "zh", "Fantasy", "series"),
        ("NG", "yo", "Drama", "movie"),
        ("JP", "ja", "Anime", "series"),
        ("IN", "hi", "Romance", "movie"),
    ]
    for idx, (cc, lang, genre, kind) in enumerate(niche_specs):
        rec = CatalogRecordV3(
            mediaKey=f"moviebox:niche_{idx}",
            title=f"Niche {cc} {genre}",
            format=kind,
            genres=[genre],
            productionCountries=[cc],
            originalLanguageCode=lang,
            country=cc,
            hydrationStatus="PARTIAL",
            popularityScore=5.0 + idx,
            imdbRating=7.8,
        )
        records[rec.canonicalId] = rec

    shard = CatalogShardV3(shardId="s0", records=records)
    kept, payload = EiV3Repository._build_serving_pool_payload({"s0": shard}, max_records=60)
    assert len(kept) == 60
    assert payload["recordCount"] == 60
    kept_ids = {r.mediaKey for r in kept}
    for idx in range(len(niche_specs)):
        assert f"moviebox:niche_{idx}" in kept_ids, f"Missing niche item {idx} in balanced serving pool"
    assert any(r.contentType == "series" for r in kept)
    assert any(r.contentType == "movie" for r in kept)


def test_personalized_relevance_beats_popular_unrelated_and_diversity_caps_apply(monkeypatch):
    _setup_env(monkeypatch)
    # Ultra-popular playable unrelated US action movie
    pop_unrelated = CatalogRecordV3(
        mediaKey="moviebox:pop_action",
        title="Mega Action Blockbuster",
        format="movie",
        genres=["Action"],
        productionCountries=["US"],
        originalLanguageCode="en",
        popularityScore=9999.0,
        imdbRating=7.6,
        hydrationStatus="COMPLETE",
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="pop_action",
                mediaKey="moviebox:pop_action",
                streamStatus="PLAYABLE",
            )
        },
    )
    # Modest-popularity Korean mystery thriller matching user taste
    niche_match = CatalogRecordV3(
        mediaKey="moviebox:kr_mystery",
        title="Quiet Fog",
        format="series",
        genres=["Mystery", "Thriller"],
        themes=["slow_burn"],
        productionCountries=["KR"],
        originalLanguageCode="ko",
        popularityScore=8.0,
        imdbRating=7.9,
        hydrationStatus="PARTIAL",
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="kr_mystery",
                mediaKey="moviebox:kr_mystery",
                streamStatus="UNKNOWN",
            )
        },
    )
    prof = UserUnderstandingProfileV3(
        scopeKey="u:pers",
        longTermInterests={"mystery": 2.0, "thriller": 1.8},
        originalLanguagePreferences={
            "ko": RegionalPreferenceEntryV3(weight=2.0, confidence=0.9, evidenceCount=4),
        },
    )

    ranked_pers, _ = asyncio.run(
        v3_catalog.retrieve_candidates_for_user(
            prof,
            records=[pop_unrelated, niche_match],
            limit=10,
            use_semantic_embeddings=False,
        )
    )
    assert [r.mediaKey for r in ranked_pers] == ["moviebox:kr_mystery", "moviebox:pop_action"]

    # Cold-start still favors bounded popularity
    ranked_cold, _ = asyncio.run(
        v3_catalog.retrieve_candidates_for_user(
            None,
            records=[pop_unrelated, niche_match],
            limit=10,
            use_semantic_embeddings=False,
        )
    )
    assert ranked_cold[0].mediaKey == "moviebox:pop_action"

    # Diversity caps: franchise<=2, primary genre<=35%, country<=50%, duplicate title version collapsed
    div_records: List[CatalogRecordV3] = [
        # Duplicate version (same norm title + kind + releaseYear)
        CatalogRecordV3(
            mediaKey="moviebox:dup_a",
            title="Mirror: Edge",
            format="movie",
            releaseYear=2023,
            genres=["Sci-Fi"],
            productionCountries=["US"],
            popularityScore=500.0,
        ),
        CatalogRecordV3(
            mediaKey="moviebox:dup_b",
            title="Mirror Edge!",
            format="movie",
            releaseYear=2023,
            genres=["Sci-Fi"],
            productionCountries=["US"],
            popularityScore=490.0,
        ),
        # 4 items in same franchise
        *[
            CatalogRecordV3(
                mediaKey=f"moviebox:fr_{i}",
                title=f"Saga Part {i}",
                franchiseStem="saga",
                format="movie",
                releaseYear=2020 + i,
                genres=["Action"],
                productionCountries=["US"],
                popularityScore=400.0 - i,
            )
            for i in range(1, 5)
        ],
        # 6 more US Drama items (to test genre & country caps)
        *[
            CatalogRecordV3(
                mediaKey=f"moviebox:us_dr_{i}",
                title=f"US Drama {i}",
                format="movie",
                releaseYear=2015 + i,
                genres=["Drama"],
                productionCountries=["US"],
                popularityScore=300.0 - i,
            )
            for i in range(1, 7)
        ],
        # Diverse alternatives from other genres & countries
        *[
            CatalogRecordV3(
                mediaKey=f"moviebox:alt_{i}",
                title=f"Alt Film {i}",
                format="series" if i % 2 == 0 else "movie",
                releaseYear=2022,
                genres=[g],
                productionCountries=[c],
                popularityScore=120.0 - i,
            )
            for i, (g, c) in enumerate(
                [("Comedy", "GB"), ("Horror", "TH"), ("Romance", "KR"), ("Anime", "JP"), ("Mystery", "FR")],
                start=1,
            )
        ],
    ]
    selected_div, _ = asyncio.run(
        v3_catalog.retrieve_candidates_for_user(
            None,
            records=div_records,
            limit=10,
            use_semantic_embeddings=False,
        )
    )
    assert len(selected_div) == 10
    # Duplicate version collapsed completely (only 1 of dup_a/dup_b)
    dup_hits = [r.mediaKey for r in selected_div if r.mediaKey in ("moviebox:dup_a", "moviebox:dup_b")]
    assert len(dup_hits) == 1
    # Franchise capped at <= 2
    assert sum(1 for r in selected_div if r.franchiseStem == "saga") <= 2
    # Primary genre capped at <= 35% of limit (3 of 10)
    assert sum(1 for r in selected_div if r.genres and r.genres[0] == "Drama") <= 3
    assert sum(1 for r in selected_div if r.genres and r.genres[0] == "Action") <= 3
    # Country capped at <= 50% of limit (5 of 10) for cold-start/general taste
    assert sum(1 for r in selected_div if r.productionCountries == ["US"]) <= 5


def test_compose_backfill_skips_zero_affinity_and_sanitizes_ungrounded_reasons_all_surfaces(monkeypatch):
    adapter = _MockAdapter()

    async def gen_handler(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps({
                "rails": [
                    {
                        "id": "scifi_picks",
                        "title": "Sci-Fi Picks",
                        "strategy": "picked_for_you",
                        "reasoning": "Because you watched Interstellar and loved it!",
                        "mediaKeys": ["moviebox:sf1", "moviebox:sf2"],
                    }
                ],
                "surpriseMediaKey": "moviebox:sf3",
                "surpriseReason": "You completed Solaris and followed its director!",
            })}]}}],
        }

    adapter.gen_handler = gen_handler
    repo_v3, _, _ = _setup_env(monkeypatch, adapter=adapter)

    # 3 sci-fi matching titles + 10 unrelated ultra-popular comedy/horror titles
    recs = [
        CatalogRecordV3(
            mediaKey=f"moviebox:sf{i}",
            title=f"SciFi Match {i}",
            genres=["Sci-Fi"],
            popularityScore=10.0 + i,
            imdbRating=8.1,
            backdropUrl=f"https://img.example/sf{i}.jpg",
            backdropWidth=1920,
            backdropHeight=1080,
        )
        for i in range(1, 5)
    ] + [
        CatalogRecordV3(
            mediaKey=f"moviebox:unrel{i}",
            title=f"Unrelated Hit {i}",
            genres=["Horror"],
            popularityScore=5000.0 + i,
            imdbRating=6.5,
        )
        for i in range(1, 10)
    ]
    repo_v3.upsert_catalog_records(recs)

    scope = "inst:s3a_backfill"
    repo_v3.set_consent(scope, ConsentUpdateRequestV3(cloudPersonalizationConsent=True, consentSource="test"))
    repo_v3.save_profile(
        scope,
        UserUnderstandingProfileV3(
            scopeKey=scope,
            profileVersion=1,
            dirty=False,
            longTermInterests={"sci-fi": 2.5},
        ),
    )

    resp = asyncio.run(
        v3_composer.compose_homepage_v3(
            scope,
            ComposeRequestV3(refresh=True, includeTonightsThree=True),
        )
    )
    comp = resp.composition
    rail = next(r for r in comp.rails if r.strategy == "picked_for_you")
    rail_keys = [it.mediaKey for it in rail.items]
    # Unrelated zero-affinity horror items MUST NOT be used to pad the Sci-Fi rail
    assert not any(k.startswith("moviebox:unrel") for k in rail_keys)
    # Ungrounded "you watched / you loved / you completed / you followed" claims MUST be sanitized everywhere
    assert "interstellar" not in rail.reasoning.lower()
    assert "you watched" not in rail.reasoning.lower()
    for it in rail.items:
        assert "interstellar" not in it.reason.lower()
        assert "you watched" not in it.reason.lower()
    if comp.surpriseMe is not None:
        assert "solaris" not in comp.surpriseMe.reason.lower()
        assert "you completed" not in comp.surpriseMe.reason.lower()
        assert "followed" not in comp.surpriseMe.reason.lower()
    for hero in comp.eiHeroPicks:
        assert "you watched" not in hero.reason.lower()
        assert "you loved" not in hero.reason.lower()

    # Check bounded popularity in _build_next_best_watch_and_tonights_picks:
    # A 10,000 popularity unrelated movie must NOT beat a strongly matched lower-popularity Sci-Fi title
    assert comp.nextBestWatch is not None
    assert comp.nextBestWatch.mediaKey.startswith("moviebox:sf")


def test_ingest_feedback_allowed_for_unset_scope_with_permanent_consent(monkeypatch):
    repo_v3, _, _ = _setup_env(monkeypatch)
    scope = "inst:unset_scope_fb"
    now_ms = int(time.time() * 1000)
    ev = FeedbackEventV3(
        feedbackId="fb-allowed-1",
        recommendationId="rec-1",
        mediaKey="moviebox:m1",
        action="open",
        createdAtMs=now_ms,
    )
    accepted, deduped, metrics = repo_v3.ingest_feedback(scope, [ev])
    assert accepted == ["fb-allowed-1"]
    assert deduped == []
    assert metrics.opens == 1


def test_feedback_reversal_reverses_genre_penalties_and_invalidates_snapshot(monkeypatch):
    db = _MemFirestore()
    repo_v3, _, headers = _setup_env(monkeypatch, db=db)
    client = TestClient(api.app)

    client.post("/ei/v3/consent", headers=headers, json={"cloudPersonalizationConsent": True})
    scope_key = client.get("/ei/v3/consent", headers=headers).json()["scopeKey"]

    rec = CatalogRecordV3(
        mediaKey="moviebox:rev_1",
        canonicalId="imdb:tt9991111",
        imdbId="tt9991111",
        title="Dark Corridor",
        genres=["Horror", "Mystery"],
        themes=["psychological"],
    )
    repo_v3.upsert_catalog_records([rec])
    repo_v3.save_snapshot(
        scope_key,
        HomepageCompositionV3(
            snapshotId="snap-before-reversal",
            scopeKey=scope_key,
            personalized=True,
            rails=[HomepageRailV3(id="r1", title="Picks", items=[HomepageRailItemV3(mediaKey="moviebox:other", title="Other")])],
        ),
    )

    now_ms = int(time.time() * 1000)
    # 1. Explicit dislike records title + attributed genre/theme penalties
    r_dis = client.post(
        "/ei/v3/feedback",
        headers=headers,
        json={
            "events": [
                {
                    "feedbackId": "fb-rev-dis-1",
                    "recommendationId": "r1",
                    "mediaKey": "moviebox:rev_1",
                    "action": "explicit_dislike",
                    "createdAtMs": now_ms,
                }
            ]
        },
    )
    assert r_dis.status_code == 200
    prof_after_dis = repo_v3.get_profile(scope_key)
    assert prof_after_dis is not None
    assert prof_after_dis.negativePreferences["title:moviebox:rev_1"] >= 1.6
    assert prof_after_dis.negativePreferences["horror"] == pytest.approx(0.4)
    assert prof_after_dis.negativePreferences["mystery"] == pytest.approx(0.4)
    assert prof_after_dis.negativePreferences["psychological"] == pytest.approx(0.4)

    # 2. Repeated dislike for the same title must NOT double-add genre penalties
    prof_dup, _, _ = v3_understanding.apply_feedback_events_to_profile_v3(
        prof_after_dis,
        [
            FeedbackEventV3(
                feedbackId="fb-rev-dis-2",
                recommendationId="r1",
                mediaKey="moviebox:rev_1",
                action="explicit_dislike",
                createdAtMs=now_ms + 50,
            )
        ],
        catalog_by_key={"moviebox:rev_1": rec},
    )
    assert prof_dup.negativePreferences["horror"] == pytest.approx(0.4)

    # 3. Unrelated dislike keeps its own genre weight intact when rev_1 is cleared
    prof_with_other, _, _ = v3_understanding.apply_feedback_events_to_profile_v3(
        prof_after_dis,
        [
            FeedbackEventV3(
                feedbackId="fb-rev-other",
                recommendationId="r1",
                mediaKey="moviebox:other_horror",
                action="explicit_dislike",
                genres=["Horror"],
                createdAtMs=now_ms + 60,
            )
        ],
    )
    assert prof_with_other.negativePreferences["horror"] == pytest.approx(0.8)
    repo_v3.save_profile(scope_key, prof_with_other)

    # 4. reaction_cleared on rev_1 removes title: keys, reverses ONLY rev_1's deltas, and invalidates snapshot
    r_clr = client.post(
        "/ei/v3/feedback",
        headers=headers,
        json={
            "events": [
                {
                    "feedbackId": "fb-rev-clr-1",
                    "recommendationId": "r1",
                    "mediaKey": "moviebox:rev_1",
                    "action": "reaction_cleared",
                    "createdAtMs": now_ms + 100,
                }
            ]
        },
    )
    assert r_clr.status_code == 200
    prof_after_clr = repo_v3.get_profile(scope_key)
    assert prof_after_clr is not None
    assert "title:moviebox:rev_1" not in prof_after_clr.negativePreferences
    assert "title:imdb:tt9991111" not in prof_after_clr.negativePreferences
    assert prof_after_clr.negativePreferences["horror"] == pytest.approx(0.4)
    assert "mystery" not in prof_after_clr.negativePreferences
    assert "psychological" not in prof_after_clr.negativePreferences
    assert prof_after_clr.dirty is True
    # Cached homepage snapshot MUST be invalidated so rev_1 immediately returns to eligibility
    assert repo_v3.get_snapshot(scope_key) is None

    # 5. Also verify unhide route path returns titles_unhidden effect & invalidates snapshot
    repo_v3.save_snapshot(
        scope_key,
        HomepageCompositionV3(snapshotId="snap-before-unhide", scopeKey=scope_key, personalized=True),
    )
    r_unh = client.post(
        "/ei/v3/feedback",
        headers=headers,
        json={
            "events": [
                {
                    "feedbackId": "fb-rev-unh-1",
                    "recommendationId": "r1",
                    "mediaKey": "moviebox:other_horror",
                    "action": "unhide",
                    "createdAtMs": now_ms + 200,
                }
            ]
        },
    )
    assert r_unh.status_code == 200
    prof_after_unh = repo_v3.get_profile(scope_key)
    assert prof_after_unh is not None
    assert "title:moviebox:other_horror" not in prof_after_unh.negativePreferences
    assert "horror" not in prof_after_unh.negativePreferences
    assert repo_v3.get_snapshot(scope_key) is None
