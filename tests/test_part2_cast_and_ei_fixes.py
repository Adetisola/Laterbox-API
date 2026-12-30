"""Regression tests for Cast About MediaWiki overhaul and EI BYW/unavailability fixes."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict

import httpx

import metadata_enrichment
from ei import v3_catalog, v3_composer
from ei.repository import InMemoryEiRepository, set_ei_repository_for_testing
from ei.v3_models import (
    CatalogRecordV3,
    ComposeRequestV3,
    ConsentUpdateRequestV3,
    ProviderPresenceV3,
)
from ei.v3_repository import EiV3Repository, reset_ei_v3_repository_for_testing
from gateway import GatewayRuntimeConfig, ModelGateway, reset_model_gateway_for_testing
from tests.test_model_gateway import _MockAdapter


def test_wikimedia_resolves_disambiguated_actor_article_and_uses_title_hint(monkeypatch):
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    metadata_enrichment.clear_caches()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/w/api.php":
            params = dict(request.url.params)
            if "titles" in params:
                # Exact page is a disambiguation page
                return httpx.Response(200, json={
                    "query": {"pages": [{
                        "pageid": 1,
                        "title": "Chris Evans",
                        "extract": "Chris Evans may refer to:",
                        "pageprops": {"disambiguation": ""},
                    }]}
                })
            # generator=search returns both the actor and the radio presenter
            return httpx.Response(200, json={
                "query": {"pages": [
                    {
                        "pageid": 2,
                        "title": "Chris Evans (presenter)",
                        "extract": "Christopher James Evans is an English presenter on radio and television.",
                        "fullurl": "https://en.wikipedia.org/wiki/Chris_Evans_(presenter)",
                        "pageprops": {"wikibase_item": "Q111", "wikibase-shortdesc": "British presenter"},
                    },
                    {
                        "pageid": 3,
                        "title": "Chris Evans (actor)",
                        "extract": (
                            "Christopher Robert Evans is an American actor. He gained worldwide recognition for "
                            "portraying Steve Rogers / Captain America in Captain America: The First Avenger (2011) "
                            "and later starred in Knives Out (2019)."
                        ),
                        "fullurl": "https://en.wikipedia.org/wiki/Chris_Evans_(actor)",
                        "pageprops": {"wikibase_item": "Q178348", "wikibase-shortdesc": "American actor"},
                    },
                ]}
            })
        if request.url.path.endswith("/Q178348/statements"):
            return httpx.Response(200, json={
                "P569": [{"rank": "normal", "value": {"type": "value", "content": {"precision": 11, "time": "+1981-06-13T00:00:00Z"}}}],
                "P19": [{"rank": "normal", "value": {"type": "value", "content": "Q100"}}],
                "P2048": [{"rank": "normal", "value": {"type": "value", "content": {"amount": "+1.83", "unit": "http://www.wikidata.org/entity/Q11573"}}}],
            })
        if request.url.path.endswith("/Q100/labels/en"):
            return httpx.Response(200, json="Boston")
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(metadata_enrichment, "_get_shared_enrichment_client", lambda: client)
        # Empty filmography list: must still verify via tmdb_title_hint!
        res = metadata_enrichment.resolve_person_metadata(
            "Chris Evans",
            [],
            tmdb_title_hint={"title": "Captain America: The First Avenger", "year": 2011, "type": "Movie"},
        )
    assert res["birthday"] == "1981-06-13"
    assert res["place_of_birth"] == "Boston"
    assert res["height_cm"] == 183
    assert res["source"] == "Wikipedia and Wikidata"
    assert "Captain America" in res["biography"]
    assert res["source_url"] == "https://en.wikipedia.org/wiki/Chris_Evans_(actor)"


def test_wikimedia_rejects_non_actor_and_unrelated_namesake(monkeypatch):
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    metadata_enrichment.clear_caches()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/w/api.php":
            return httpx.Response(200, json={
                "query": {"pages": [{
                    "pageid": 10,
                    "title": "Jane Doe",
                    "extract": "Jane Doe is an American politician who served in Congress.",
                    "pageprops": {"wikibase_item": "Q999", "wikibase-shortdesc": "American politician"},
                }]}
            })
        if request.url.path.endswith("/Q999/statements"):
            return httpx.Response(200, json={})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(metadata_enrichment, "_get_shared_enrichment_client", lambda: client)
        res = metadata_enrichment.resolve_person_metadata(
            "Jane Doe", [{"title": "The Godfather", "year": 1972, "type": "Movie"}],
        )
    assert res == {}


def test_top_rated_blocks_unavailable_and_observed_provider_duplicates():
    repo = EiV3Repository()
    unavail = CatalogRecordV3(
        canonicalId="imdb:tt7770001",
        mediaKey="moviebox:u1",
        providerId="moviebox",
        titleId="u1",
        title="Unavailable Hit",
        contentType="movie",
        releaseDate="2023-05-01",
        releaseYear=2023,
        imdbRating=9.5,
        imdbRatingCount=50_000,
        available=False,
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="u1",
                mediaKey="moviebox:u1",
                catalogAvailable=False,
                providerAvailable=False,
                streamStatus="UNAVAILABLE",
                hasResourceFlag=False,
            )
        },
    )
    observed_dup = CatalogRecordV3(
        canonicalId="alt:u1_dup",
        mediaKey="moviebox:u1_alt",
        providerId="moviebox",
        titleId="u1_alt",
        title="Unavailable Hit",
        contentType="movie",
        releaseDate="2023-05-01",
        releaseYear=2023,
        imdbRating=9.5,
        imdbRatingCount=50_000,
        available=True,
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="u1",
                mediaKey="moviebox:u1",
                catalogAvailable=True,
                providerAvailable=True,
                streamStatus="PLAYABLE",
                hasResourceFlag=True,
            )
        },
    )
    good = CatalogRecordV3(
        canonicalId="imdb:tt7770002",
        mediaKey="moviebox:g1",
        providerId="moviebox",
        titleId="g1",
        title="Playable Classic",
        contentType="movie",
        releaseDate="2022-04-01",
        releaseYear=2022,
        imdbRating=8.4,
        imdbRatingCount=40_000,
        available=True,
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="g1",
                mediaKey="moviebox:g1",
                catalogAvailable=True,
                providerAvailable=True,
                streamStatus="PLAYABLE",
                hasResourceFlag=True,
            )
        },
    )
    repo.upsert_catalog_records([unavail, good])
    v3_catalog._TOP_RATED_PROVIDER_POOLS.clear()
    v3_catalog.cache_top_rated_records(1, [observed_dup])
    try:
        top = v3_catalog.get_top_rated_catalog_records(repo, None, excluded_keys=set())
    finally:
        v3_catalog._TOP_RATED_PROVIDER_POOLS.clear()

    titles = [r.title for r in top]
    assert titles == ["Playable Classic"]


def test_byw_rail_title_always_matches_anchor_and_never_pads_with_unrelated_items(monkeypatch):
    monkeypatch.setenv("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", "false")
    set_ei_repository_for_testing(InMemoryEiRepository())
    repo = reset_ei_v3_repository_for_testing(EiV3Repository())
    v3_composer._NON_PERS_CACHE.clear()

    adapter = _MockAdapter()

    async def gen_handler(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        plan = {
            "rails": [
                {
                    "id": "byw_mismatch",
                    "title": "Because You Watched Completely Wrong Title",
                    "strategy": "because_you_enjoyed",
                    "anchorMediaKey": "moviebox:anchor_a",
                    "reasoning": "Similar vibes.",
                    # Include 2 real sci-fi matches + 1 totally unrelated comedy
                    "mediaKeys": ["moviebox:scifi_1", "moviebox:scifi_2", "moviebox:romcom_1"],
                },
                {
                    "id": "byw_ambiguous",
                    "title": "Because You Watched Mystery",
                    "strategy": "because_you_enjoyed",
                    "reasoning": "Random items with no anchor.",
                    "mediaKeys": ["moviebox:romcom_1"],
                },
            ]
        }
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}]}

    adapter.gen_handler = gen_handler
    pol = GatewayRuntimeConfig()
    reset_model_gateway_for_testing(ModelGateway(adapter=adapter, policy_loader=lambda: pol))

    def _rec(sid: str, title: str, genres, lang="en", content_type="movie", release_year=2023):
        return CatalogRecordV3(
            canonicalId=f"imdb:tt888{sid}",
            mediaKey=f"moviebox:{sid}",
            providerId="moviebox",
            titleId=sid,
            title=title,
            contentType=content_type,
            format=content_type,
            genres=list(genres),
            originalLanguageCode=lang,
            releaseDate=f"{release_year}-01-01",
            releaseYear=release_year,
            available=True,
            providers={
                "moviebox": ProviderPresenceV3(
                    providerId="moviebox",
                    providerItemId=sid,
                    mediaKey=f"moviebox:{sid}",
                    catalogAvailable=True,
                    providerAvailable=True,
                    streamStatus="PLAYABLE",
                    hasResourceFlag=True,
                )
            },
        )

    repo.upsert_catalog_records([
        _rec("anchor_a", "Interstellar Horizon", ["Sci-Fi", "Thriller"]),
        _rec("scifi_1", "Orbital Drift", ["Sci-Fi", "Thriller"]),
        _rec("scifi_2", "Starlight Echo", ["Sci-Fi", "Thriller"]),
        _rec("romcom_1", "Wedding Bakery", ["Romance", "Comedy"], lang="fr", content_type="series", release_year=1998),
        _rec("romcom_2", "Sunny Bistro", ["Romance", "Comedy"], lang="de", content_type="series", release_year=1995),
    ])

    scope = "install:inst-byw-fix"
    repo.set_consent(scope, ConsentUpdateRequestV3(cloudPersonalizationConsent=True, consentSource="test"))
    res = asyncio.run(
        v3_composer.compose_homepage_v3(
            scope,
            ComposeRequestV3(
                refresh=True,
                watchHistoryKeys=["moviebox:anchor_a"],
                completedKeys=["moviebox:anchor_a"],
            ),
        )
    )
    byw_rails = [r for r in res.composition.rails if r.strategy == "because_you_enjoyed"]
    assert len(byw_rails) == 1
    rail = byw_rails[0]
    assert rail.anchorMediaKey == "moviebox:anchor_a"
    assert rail.title == "Because You Watched Interstellar Horizon"
    item_keys = {it.mediaKey for it in rail.items}
    assert "moviebox:scifi_1" in item_keys
    assert "moviebox:scifi_2" in item_keys
    assert "moviebox:romcom_1" not in item_keys
    assert "moviebox:romcom_2" not in item_keys
    reserve_keys = {it.mediaKey for it in rail.reserveItems}
    assert "moviebox:romcom_1" not in reserve_keys
    assert "moviebox:romcom_2" not in reserve_keys


# ---------------------------------------------------------------------------
# Round 4 regression tests covering all 9 Cast/EI findings
# ---------------------------------------------------------------------------


def test_wikimedia_search_params_include_exlimit_gsrnamespace_and_strip_quotes(monkeypatch):
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    metadata_enrichment.clear_caches()
    captured_search_params: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/w/api.php":
            params = dict(request.url.params)
            if params.get("generator") == "search":
                captured_search_params.append(params)
            return httpx.Response(200, json={"query": {"pages": []}})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(metadata_enrichment, "_get_shared_enrichment_client", lambda: client)
        res = metadata_enrichment.resolve_person_metadata(
            'Actor "Quote" Test',
            [{"title": "Unique SciFi Odyssey", "year": 2024, "type": "Movie"}],
        )
    assert res == {}
    assert len(captured_search_params) == 1
    sp = captured_search_params[0]
    assert sp["exlimit"] == "5"
    assert sp["gsrnamespace"] == "0"
    assert sp["gsrsearch"] == '"Actor Quote Test" actor OR actress OR film OR television'


def test_wikimedia_generic_phrases_finditer_and_tight_short_title_year_proximity():
    # Generic English phrases / stopwords must never match or count as distinctive without year proximity
    generic_intro = (
        "John Smith is an American actor and director living in New York. "
        "He wrote about my life on the show and on air together with the movie and the series in 1995."
    )
    generic_credits = [
        ("newyork", "new york", 2020, "movie"),
        ("mylife", "my life", 2021, "movie"),
        ("theshow", "the show", 2022, "tv"),
        ("onair", "on air", 2023, "tv"),
        ("american", "american", 2024, "movie"),
        ("director", "director", 2024, "movie"),
        ("together", "together", 2024, "movie"),
        ("themovie", "the movie", 2024, "movie"),
        ("theseries", "the series", 2024, "tv"),
    ]
    assert metadata_enrichment._score_extract_credit_matches(generic_intro, generic_credits) == (0, 0)

    # Multiple occurrences: first occurrence is far from year (2013), second occurrence is right next to 2013!
    multi_occ_intro = (
        "She spoke about her career in television for many years and worked with many directors "
        "across several decades including 1999 and 2005 before starring in Her (2013)."
    )
    assert metadata_enrichment._score_extract_credit_matches(
        multi_occ_intro, [("her", "her", 2013, "movie")]
    ) == (1, 1)

    # Short/non-distinctive title with year far away (> 40 chars) must NOT match
    distant_year_intro = (
        "She starred in Her and later became a very prolific producer of documentary films and series "
        "that eventually premiered at festivals in 2013."
    )
    assert metadata_enrichment._score_extract_credit_matches(
        distant_year_intro, [("her", "her", 2013, "movie")]
    ) == (0, 0)


def test_wikimedia_credit_entries_emit_both_title_and_original_title():
    entries = metadata_enrichment._credit_entries_for_wikimedia(
        [{"title": "Squid Game", "original_title": "오징어 게임", "year": 2021, "type": "Series"}],
        tmdb_title_hint={"title": "기생충", "original_title": "Parasite", "year": 2019, "type": "Movie"},
    )
    assert ("squidgame", "squid game", 2021, "tv") in entries
    assert ("parasite", "parasite", 2019, "movie") in entries
    # Dedup by (compact, year) when both title and original_title normalize identically
    dedup = metadata_enrichment._credit_entries_for_wikimedia(
        [{"title": "Inception", "original_title": "Inception", "year": 2010, "type": "Movie"}]
    )
    assert dedup == [("inception", "inception", 2010, "movie")]


def test_wikimedia_cache_key_includes_kind_and_hint_checks_original_title(monkeypatch):
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    metadata_enrichment.clear_caches()
    calls: list[str] = []

    def fake_wiki(name, wiki_credits, *, credit_entries=None):
        calls.append(repr((name, sorted(wiki_credits), credit_entries)))
        return {
            "biography": f"Bio for {name} ({len(calls)})",
            "source": "Wikipedia",
            "source_url": "https://en.wikipedia.org/wiki/Test",
        }

    monkeypatch.setattr(metadata_enrichment, "_wikimedia_person_metadata", fake_wiki)
    r_movie = metadata_enrichment.resolve_person_metadata(
        "Sample Actor",
        [{"title": "Shared Title", "year": 2022, "type": "Movie"}],
    )
    r_tv = metadata_enrichment.resolve_person_metadata(
        "Sample Actor",
        [{"title": "Shared Title", "year": 2022, "type": "Series"}],
    )
    assert len(calls) == 2
    assert r_movie["biography"] != r_tv["biography"]

    # tmdb_title_hint with non-Latin title and English original_title must be added to wiki_credits
    metadata_enrichment.resolve_person_metadata(
        "Lee Jung-jae",
        [],
        tmdb_title_hint={"title": "오징어 게임", "original_title": "Squid Game", "year": 2021, "type": "Series"},
    )
    assert "squidgame" in calls[-1]
    assert "'tv'" in calls[-1]


def test_wikidata_date_guards_non_string_and_height_supports_feet_and_inches(monkeypatch):
    assert metadata_enrichment._wikidata_date({"precision": 11, "time": 19900101}) is None
    assert metadata_enrichment._wikidata_date({"precision": 11, "time": None}) is None
    assert metadata_enrichment._wikidata_date({"precision": 11, "time": ["bad"]}) is None
    assert metadata_enrichment._wikidata_date({"precision": 11, "time": "+1990-05-20T00:00:00Z"}) == "1990-05-20"

    for unit_qid, amount, expected_cm in (
        ("Q11573", "+1.83", 183),
        ("Q174728", "+183", 183),
        ("Q3710", "+6.0", 183),
        ("Q218593", "+72", 183),
    ):
        monkeypatch.delenv("TMDB_API_KEY", raising=False)
        metadata_enrichment.clear_caches()

        def handler(request: httpx.Request, _u=unit_qid, _a=amount) -> httpx.Response:
            if request.url.path == "/w/api.php":
                return httpx.Response(200, json={
                    "query": {"pages": [{
                        "pageid": 99,
                        "title": "Tall Actor",
                        "extract": "Tall Actor is an American actor known for Quantum Horizon (2022).",
                        "fullurl": "https://en.wikipedia.org/wiki/Tall_Actor",
                        "pageprops": {"wikibase_item": "Q555", "wikibase-shortdesc": "American actor"},
                    }]}
                })
            if request.url.path.endswith("/Q555/statements"):
                return httpx.Response(200, json={
                    "P2048": [{"rank": "normal", "value": {"type": "value", "content": {
                        "amount": _a,
                        "unit": f"http://www.wikidata.org/entity/{_u}",
                    }}}]
                })
            return httpx.Response(404)

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            monkeypatch.setattr(metadata_enrichment, "_get_shared_enrichment_client", lambda: client)
            res = metadata_enrichment.resolve_person_metadata(
                "Tall Actor", [{"title": "Quantum Horizon", "year": 2022, "type": "Movie"}]
            )
        assert res["height_cm"] == expected_cm, f"Failed for {unit_qid}"


def test_byw_prefix_stripping_alias_resolution_and_empty_pool_skipped(monkeypatch):
    monkeypatch.setenv("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", "false")
    set_ei_repository_for_testing(InMemoryEiRepository())
    repo = reset_ei_v3_repository_for_testing(EiV3Repository())
    v3_composer._NON_PERS_CACHE.clear()

    adapter = _MockAdapter()

    async def gen_handler(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        plan = {
            "rails": [
                # 1. Substring trap: "Because You Watched Mystery" must NOT match anchor "You"
                {
                    "id": "byw_substring_trap",
                    "title": "Because You Watched Mystery",
                    "strategy": "because_you_enjoyed",
                    "reasoning": "Should be rejected.",
                    "mediaKeys": ["moviebox:romcom_1"],
                },
                # 2. Exact title match after stripping prefix: "Because You Watched You" -> matches anchor "You"
                {
                    "id": "byw_exact_you",
                    "title": "Because You Watched You",
                    "strategy": "because_you_enjoyed",
                    "reasoning": "Psychological thrillers.",
                    "mediaKeys": ["moviebox:thriller_1"],
                },
                # 3. Alias anchor (canonicalId) resolves to arec.mediaKey
                {
                    "id": "byw_alias",
                    "title": "Because You Watched Something Else",
                    "strategy": "because_you_enjoyed",
                    "anchorMediaKey": "imdb:tt999anchor_b",
                    "reasoning": "Space adventures.",
                    "mediaKeys": ["moviebox:scifi_1"],
                },
                # 4. Anchor with empty dedicated pool must be skipped completely
                {
                    "id": "byw_empty_pool",
                    "title": "Because You Watched Isolated Film",
                    "strategy": "because_you_enjoyed",
                    "anchorMediaKey": "moviebox:anchor_isolated",
                    "reasoning": "Should be skipped.",
                    "mediaKeys": ["moviebox:romcom_1"],
                },
            ]
        }
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}]}

    adapter.gen_handler = gen_handler
    pol = GatewayRuntimeConfig()
    reset_model_gateway_for_testing(ModelGateway(adapter=adapter, policy_loader=lambda: pol))

    def _rec(sid: str, title: str, genres, lang="en", content_type="movie", release_year=2023):
        return CatalogRecordV3(
            canonicalId=f"imdb:tt999{sid}",
            mediaKey=f"moviebox:{sid}",
            providerId="moviebox",
            titleId=sid,
            title=title,
            contentType=content_type,
            format=content_type,
            genres=list(genres),
            originalLanguageCode=lang,
            releaseDate=f"{release_year}-01-01",
            releaseYear=release_year,
            available=True,
            providers={
                "moviebox": ProviderPresenceV3(
                    providerId="moviebox",
                    providerItemId=sid,
                    mediaKey=f"moviebox:{sid}",
                    catalogAvailable=True,
                    providerAvailable=True,
                    streamStatus="PLAYABLE",
                    hasResourceFlag=True,
                )
            },
        )

    repo.upsert_catalog_records([
        _rec("anchor_you", "You", ["Thriller", "Crime"], content_type="series"),
        _rec("thriller_1", "Dark Stalker", ["Thriller", "Crime"], content_type="series"),
        _rec("anchor_b", "Nebula Crossing", ["Sci-Fi", "Adventure"]),
        _rec("scifi_1", "Cosmic Drift", ["Sci-Fi", "Adventure"]),
        _rec("anchor_isolated", "Isolated Film", ["Documentary"], lang="ja", release_year=1982),
        _rec("romcom_1", "Wedding Bakery", ["Romance", "Comedy"], lang="fr", content_type="series", release_year=1998),
    ])

    scope = "install:inst-byw-round4"
    repo.set_consent(scope, ConsentUpdateRequestV3(cloudPersonalizationConsent=True, consentSource="test"))
    # Force empty pool for anchor_isolated even if similarity finds anything
    orig_sim = v3_composer.retrieve_similar_candidates_for_anchor

    def _patched_sim(anchor, *args, **kwargs):
        if anchor.mediaKey == "moviebox:anchor_isolated":
            return []
        return orig_sim(anchor, *args, **kwargs)

    monkeypatch.setattr(v3_composer, "retrieve_similar_candidates_for_anchor", _patched_sim)

    res = asyncio.run(
        v3_composer.compose_homepage_v3(
            scope,
            ComposeRequestV3(
                refresh=True,
                watchHistoryKeys=["moviebox:anchor_you", "moviebox:anchor_b", "moviebox:anchor_isolated"],
                completedKeys=["moviebox:anchor_you", "moviebox:anchor_b", "moviebox:anchor_isolated"],
            ),
        )
    )
    byw_rails = [r for r in res.composition.rails if r.strategy == "because_you_enjoyed"]
    anchors = {r.anchorMediaKey: r for r in byw_rails}
    assert "moviebox:anchor_isolated" not in anchors
    assert "imdb:tt999anchor_b" not in anchors
    assert "moviebox:anchor_b" in anchors
    assert anchors["moviebox:anchor_b"].title == "Because You Watched Nebula Crossing"
    assert "moviebox:anchor_you" in anchors
    assert anchors["moviebox:anchor_you"].title == "Because You Watched You"
    for r in byw_rails:
        assert "moviebox:romcom_1" not in {it.mediaKey for it in r.items}
        assert "moviebox:romcom_1" not in {it.mediaKey for it in r.reserveItems}


def test_top_rated_scoring_index_blocks_full_record_identity_keys_for_observed_duplicates():
    from ei.v3_repository import CatalogIndexEntry

    unavail_rec = CatalogRecordV3(
        canonicalId="imdb:tt6660001",
        mediaKey="moviebox:unavail_mk",
        providerId="moviebox",
        titleId="orig_tid_666",
        title="Unavailable Indexed Hit",
        contentType="movie",
        releaseDate="2023-01-01",
        releaseYear=2023,
        imdbRating=9.6,
        imdbRatingCount=80_000,
        available=False,
        providers={
            "altprov:999": ProviderPresenceV3(
                providerId="altprov",
                providerItemId="999",
                mediaKey="",
                catalogAvailable=False,
                providerAvailable=False,
                streamStatus="UNAVAILABLE",
                hasResourceFlag=False,
            )
        },
    )
    good_rec = CatalogRecordV3(
        canonicalId="imdb:tt6660002",
        mediaKey="moviebox:good_mk",
        providerId="moviebox",
        titleId="good_tid",
        title="Playable Indexed Film",
        contentType="movie",
        releaseDate="2022-01-01",
        releaseYear=2022,
        imdbRating=8.5,
        imdbRatingCount=50_000,
        available=True,
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="good_tid",
                mediaKey="moviebox:good_mk",
                catalogAvailable=True,
                providerAvailable=True,
                streamStatus="PLAYABLE",
                hasResourceFlag=True,
            )
        },
    )
    # Observed duplicate shares ONLY providerId:titleId ("moviebox:orig_tid_666") with unavailable record
    observed_dup_by_tid = CatalogRecordV3(
        canonicalId="dup:canon_tid",
        mediaKey="dup:mk_tid",
        providerId="moviebox",
        titleId="orig_tid_666",
        title="Unavailable Indexed Hit (dup tid)",
        contentType="movie",
        releaseDate="2023-01-01",
        releaseYear=2023,
        imdbRating=9.6,
        imdbRatingCount=80_000,
        available=True,
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="orig_tid_666",
                mediaKey="dup:mk_tid",
                catalogAvailable=True,
                providerAvailable=True,
                streamStatus="PLAYABLE",
                hasResourceFlag=True,
            )
        },
    )
    # Observed duplicate shares ONLY pkey ("altprov:999") with unavailable record
    observed_dup_by_pkey = CatalogRecordV3(
        canonicalId="dup:canon_pkey",
        mediaKey="dup:mk_pkey",
        providerId="other",
        titleId="other_id",
        title="Unavailable Indexed Hit (dup pkey)",
        contentType="movie",
        releaseDate="2023-01-01",
        releaseYear=2023,
        imdbRating=9.5,
        imdbRatingCount=80_000,
        available=True,
        providers={
            "altprov:999": ProviderPresenceV3(
                providerId="altprov",
                providerItemId="999",
                mediaKey="dup:mk_pkey",
                catalogAvailable=True,
                providerAvailable=True,
                streamStatus="PLAYABLE",
                hasResourceFlag=True,
            )
        },
    )

    class _IndexedRepo:
        def __init__(self):
            self.hydrated_batches = []

        def get_catalog_scoring_index(self, include_unavailable=False):
            recs = [unavail_rec, good_rec] if include_unavailable else [good_rec]
            return [CatalogIndexEntry.from_record(r) for r in recs]

        def get_catalog_records_by_ids(self, cids):
            self.hydrated_batches.append(list(cids))
            mapping = {r.canonicalId: r for r in (unavail_rec, good_rec)}
            return {cid: mapping[cid] for cid in cids if cid in mapping}

    indexed_repo = _IndexedRepo()
    v3_catalog._TOP_RATED_PROVIDER_POOLS.clear()
    v3_catalog.cache_top_rated_records(1, [observed_dup_by_tid, observed_dup_by_pkey])
    try:
        top = v3_catalog.get_top_rated_catalog_records(indexed_repo, None, excluded_keys=set())
    finally:
        v3_catalog._TOP_RATED_PROVIDER_POOLS.clear()

    assert [r.title for r in top] == ["Playable Indexed Film"]
    # Blocked entries must never trigger point hydration reads in get_catalog_records_by_ids
    assert all(unavail_rec.canonicalId not in batch for batch in indexed_repo.hydrated_batches)


def test_wikidata_null_value_claims_do_not_crash():
    claims = {
        "P106": [
            {"rank": "normal", "value": None},
            {"rank": "normal", "value": {"type": "value", "content": "Q33999"}},
        ],
        "P569": [
            {"rank": "preferred", "value": None},
            {"rank": "normal", "value": {"type": "value", "content": {"time": "+1981-06-13T00:00:00Z", "precision": 11}}},
        ],
    }
    assert metadata_enrichment._wikidata_has_screen_occupation(claims) is True
    assert metadata_enrichment._wikidata_date(metadata_enrichment._wikidata_claim(claims, "P569")) == "1981-06-13"


def test_byw_rejected_non_anchor_items_remain_available_for_later_rails(monkeypatch):
    """Items pruned by the anchored-BYW filter must not pollute used_item_keys for later rails."""
    monkeypatch.setenv("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", "false")
    set_ei_repository_for_testing(InMemoryEiRepository())
    repo = reset_ei_v3_repository_for_testing(EiV3Repository())
    v3_composer._NON_PERS_CACHE.clear()

    adapter = _MockAdapter()

    async def gen_handler(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        plan = {
            "rails": [
                {
                    "id": "rail_byw",
                    "title": "Because You Watched Breaking Bad",
                    "strategy": "because_you_enjoyed",
                    "anchorMediaKey": "moviebox:anchor_bb",
                    "mediaKeys": ["moviebox:bcs", "moviebox:barbie"],
                    "reasoning": "Same world as Breaking Bad.",
                },
                {
                    "id": "rail_picked",
                    "title": "Picked For You",
                    "strategy": "picked_for_you",
                    "mediaKeys": ["moviebox:barbie", "moviebox:dune"],
                    "reasoning": "Matches your taste.",
                },
            ]
        }
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}]}

    adapter.gen_handler = gen_handler
    pol = GatewayRuntimeConfig()
    reset_model_gateway_for_testing(ModelGateway(adapter=adapter, policy_loader=lambda: pol))

    def _rec(sid: str, title: str, genres, content_type="movie", lang="en"):
        return CatalogRecordV3(
            canonicalId=f"imdb:tt777{sid}",
            mediaKey=f"moviebox:{sid}",
            providerId="moviebox",
            titleId=sid,
            title=title,
            contentType=content_type,
            format=content_type,
            genres=list(genres),
            originalLanguageCode=lang,
            releaseDate="2023-01-01",
            releaseYear=2023,
            available=True,
            providers={
                "moviebox": ProviderPresenceV3(
                    providerId="moviebox",
                    providerItemId=sid,
                    mediaKey=f"moviebox:{sid}",
                    catalogAvailable=True,
                    providerAvailable=True,
                    streamStatus="PLAYABLE",
                    hasResourceFlag=True,
                )
            },
        )

    anchor = _rec("anchor_bb", "Breaking Bad", ["Crime", "Drama"], content_type="series")
    match1 = _rec("bcs", "Better Call Saul", ["Crime", "Drama"], content_type="series")
    unrelated = _rec("barbie", "Barbie", ["Comedy", "Fantasy"], content_type="movie")
    picked2 = _rec("dune", "Dune", ["Sci-Fi", "Adventure"], content_type="movie")
    repo.upsert_catalog_records([anchor, match1, unrelated, picked2])

    scope = "install:inst-byw-dedup-r5"
    repo.set_consent(scope, ConsentUpdateRequestV3(cloudPersonalizationConsent=True, consentSource="test"))

    # Restrict anchor_bb's similar pool strictly to Better Call Saul so Barbie is pruned from BYW
    monkeypatch.setattr(
        v3_composer,
        "retrieve_similar_candidates_for_anchor",
        lambda a, *args, **kwargs: [match1] if a.mediaKey == anchor.mediaKey else [],
    )

    res = asyncio.run(
        v3_composer.compose_homepage_v3(
            scope,
            ComposeRequestV3(
                refresh=True,
                watchHistoryKeys=[anchor.mediaKey],
                completedKeys=[anchor.mediaKey],
            ),
        )
    )
    byw_rails = [r for r in res.composition.rails if r.strategy == "because_you_enjoyed"]
    picked_rails = [r for r in res.composition.rails if r.strategy == "picked_for_you"]
    assert byw_rails and [i.mediaKey for i in byw_rails[0].items] == [match1.mediaKey]
    # Barbie was pruned from BYW, so it MUST survive in Picked For You!
    assert picked_rails and unrelated.mediaKey in [i.mediaKey for i in picked_rails[0].items]
