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
