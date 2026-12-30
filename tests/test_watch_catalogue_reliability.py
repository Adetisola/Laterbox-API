"""Regression coverage for cast hydration, Top Rated, and sparse EI rails."""

import json
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient

import api
import metadata_enrichment
from ei import v3_catalog, v3_composer
from ei.v3_models import UserUnderstandingProfileV3
from ei.v3_repository import CatalogIndexEntry
from tests.test_ei_v3_composer_resolve import _MockAdapter, _setup


def _subject(sid, title, *, rating="8.5", votes=35_000, **fields):
    return {
        "subjectId": str(sid), "subjectType": 1, "title": title, "releaseDate": "2023-01-01",
        "imdbRatingValue": rating, "imdbRatingCount": votes, "hasResource": True,
        **fields,
    }


def _api_client(monkeypatch, eng):
    monkeypatch.setattr(api, "_get_engine", lambda: eng)
    monkeypatch.setattr(v3_catalog, "_TOP_RATED_PROVIDER_POOLS", {})
    monkeypatch.setitem(api.app.dependency_overrides, api.security.require_api_auth, lambda: None)
    return TestClient(api.app)


@pytest.mark.parametrize(("page", "expected_upstream"), [(1, [1, 2, 3]), (2, [3, 4, 5])])
def test_staff_titles_legacy_page_is_sliced_from_bounded_upstream_pages(monkeypatch, page, expected_upstream):
    eng = api.MovieBoxEngine()
    client = _api_client(monkeypatch, eng)
    calls = []

    def fetch(url, **kwargs):
        query = parse_qs(urlsplit(url).query)
        size = int(query["perPage"][0])
        upstream_page = int(query["page"][0])
        calls.append((upstream_page, size))
        assert size == 24
        low = (upstream_page - 1) * size + 1
        high = min(upstream_page * size, 110)
        return httpx.Response(200, json={"data": {
            "items": [_subject(i, f"Credit {i}") for i in range(low, high + 1)],
            "pager": {"totalCount": 110},
        }})

    monkeypatch.setattr(eng, "_http_get", fetch)
    response = client.get("/staff/252/titles", params={"page": page, "per_page": 50})
    assert response.status_code == 200
    assert response.json()["total"] == 110
    assert [int(item["subject_id"]) for item in response.json()["items"]] == list(range((page - 1) * 50 + 1, page * 50 + 1))
    assert calls == [(p, 24) for p in expected_upstream]


@pytest.mark.parametrize("cached_credit", [False, True])
def test_staff_about_survives_filmography_outage_with_verified_combined_credits(monkeypatch, cached_credit):
    eng = api.MovieBoxEngine()
    client = _api_client(monkeypatch, eng)
    monkeypatch.setattr(eng, "_http_get", lambda *args, **kwargs: httpx.Response(503))
    monkeypatch.setenv("TMDB_API_KEY", "unit-test-key")
    monkeypatch.setattr(metadata_enrichment, "_person_metadata_cache", {})
    paths = []

    def tmdb(request):
        path = request.url.path
        paths.append(path.removeprefix("/3"))
        responses = {
            "/search/person": {"results": [
                {"id": 15, "name": "Taylor Sullivan", "known_for": []},
                {"id": 16, "name": "Taylor Sullivan", "known_for": []},
            ]},
            "/person/15/combined_credits": {"cast": [
                {"media_type": "tv", "name": "Credit from a TV Series", "first_air_date": "2021-06-12"},
            ]},
            "/person/16/combined_credits": {"cast": [
                {"media_type": "tv", "name": "Credit from a TV Series", "first_air_date": "2020-06-12"},
            ]},
            "/person/15": {
                "biography": "Taylor Sullivan is a stage and television actor.",
                "birthday": "1980-04-04",
                "place_of_birth": "Toronto",
                "height_cm": 175,
            },
        }
        return httpx.Response(200, json=responses[path.removeprefix("/3")])

    params = {"per_page": 50}
    if cached_credit:
        eng._detail_cache["552"] = (float("inf"), {
            "subject_id": "552", "title": "Credit from a TV Series", "subject_type": 2, "release_date": "2021-06-12",
            "stars": [{"staff_id": "252", "name": "Taylor Sullivan"}],
        })
    else:
        params.update({
            "person_name": "Taylor Sullivan", "title_name": "Credit from a TV Series", "title_year": 2021, "media_type": "tv",
        })
    with httpx.Client(transport=httpx.MockTransport(tmdb)) as tmdb_client:
        monkeypatch.setattr(metadata_enrichment, "_get_shared_enrichment_client", lambda: tmdb_client)
        response = client.get("/staff/252/titles", params=params)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "private, no-store"
    body = response.json()
    assert body["items"] == []
    assert body["credits_error"] == "filmography_unavailable"
    assert body["person"]["biography"].startswith("Taylor Sullivan")
    assert body["person"]["birthday"] == "1980-04-04"
    assert body["person"]["place_of_birth"] == "Toronto"
    assert body["person"]["height_cm"] == 175
    assert paths == ["/search/person", "/person/15/combined_credits", "/person/16/combined_credits", "/person/15"]


def _wikimedia_profile(*, extract_html):
    return {
        "type": "standard", "title": "Lily Collins", "description": "English and American actress",
        "wikibase_item": "Q229184", "extract": "Lily Collins is an actress from Guildford.",
        "extract_html": extract_html,
    }


def _wikidata_claim(value):
    return [{"rank": "normal", "value": {"type": "value", "content": value}}]


@pytest.mark.parametrize("tmdb_key", [None, "rejected-test-key"])
def test_staff_titles_include_verified_wikimedia_bio_on_short_credit_pages(monkeypatch, tmdb_key):
    if tmdb_key:
        monkeypatch.setenv("TMDB_API_KEY", tmdb_key)
    else:
        monkeypatch.delenv("TMDB_API_KEY", raising=False)
    monkeypatch.setattr(metadata_enrichment, "_person_metadata_cache", {})
    eng = api.MovieBoxEngine()
    client = _api_client(monkeypatch, eng)

    def fetch(url, **kwargs):
        page = int(parse_qs(urlsplit(url).query)["page"][0])
        start = (page - 1) * 24 + 1
        items = [_subject(i, f"Credit {i}") for i in range(start, start + 24)]
        if page == 1:
            items[0] = _subject(1, "Abduction", releaseDate="2011-09-23")
            items[1] = _subject(2, "Mirror Mirror", releaseDate="2012-03-30")
            items.pop()
        return httpx.Response(200, json={"data": {
            "items": items, "pager": {"hasMore": True, "totalCount": 206},
        }})

    def _mw_response(title: str, extract: str, *, pageid: int = 100, shortdesc: str = "English actress", qid: str = "Q229184", fullurl: str = "https://en.wikipedia.org/wiki/Lily_Collins"):
        return {
            "query": {
                "pages": [{
                    "pageid": pageid,
                    "title": title,
                    "extract": extract,
                    "fullurl": fullurl,
                    "pageprops": {"wikibase_item": qid, "wikibase-shortdesc": shortdesc},
                }]
            }
        }

    def metadata(request):
        if request.url.host == "api.themoviedb.org":
            return httpx.Response(401)
        if request.url.path == "/w/api.php":
            return httpx.Response(200, json=_mw_response(
                "Lily Collins",
                "Lily Collins is an actress from Guildford. She appeared in Abduction (2011) and Mirror Mirror (2012).",
            ))
        profiles = {
            "/w/rest.php/wikibase/v1/entities/items/Q229184/statements": {
                "P569": _wikidata_claim({"precision": 11, "time": "+1989-03-18T00:00:00Z"}),
                "P19": _wikidata_claim("Q213465"),
                "P2048": _wikidata_claim({"amount": "+1.65", "unit": "http://www.wikidata.org/entity/Q11573"}),
            },
            "/w/rest.php/wikibase/v1/entities/items/Q213465/labels/en": "Guildford",
        }
        return httpx.Response(200, json=profiles[request.url.path])

    monkeypatch.setattr(eng, "_http_get", fetch)
    with httpx.Client(transport=httpx.MockTransport(metadata)) as metadata_client:
        monkeypatch.setattr(metadata_enrichment, "_get_shared_enrichment_client", lambda: metadata_client)
        path = "/staff/2427409417126694584/titles"
        small = client.get(path, params={"person_name": "Lily Collins", "per_page": 24})
        large = client.get(path, params={"person_name": "Lily Collins", "per_page": 50})
        next_page = client.get(path, params={"person_name": "Lily Collins", "per_page": 50, "page": 2})

    for response, count in ((small, 23), (large, 49)):
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 206
        assert len(body["items"]) == count
        assert body["person"] == {
            "biography": "Lily Collins is an actress from Guildford. She appeared in Abduction (2011) and Mirror Mirror (2012).",
            "birthday": "1989-03-18",
            "deathday": None, "place_of_birth": "Guildford", "height_cm": 165,
            "source": "Wikipedia and Wikidata", "source_url": "https://en.wikipedia.org/wiki/Lily_Collins",
            "biography_license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        }
    assert large.json()["items"][-1]["subject_id"] == "50"
    assert next_page.json()["items"][0]["subject_id"] == "51"


@pytest.mark.parametrize("tvmaze_birthday, ambiguity", [("1989-03-18", False), ("1990-03-18", False), ("1989-03-18", True)])
def test_wikimedia_tv_verification_requires_a_unique_credit_and_matching_birth_date(monkeypatch, tvmaze_birthday, ambiguity):
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    monkeypatch.setattr(metadata_enrichment, "_person_metadata_cache", {})

    def metadata(request):
        path = request.url.path
        if path == "/w/api.php":
            return httpx.Response(200, json={"query": {"pages": [{
                "pageid": 100,
                "title": "Lily Collins",
                "extract": "Lily Collins is an actress from Guildford. She appeared in Other Work (2011).",
                "fullurl": "https://en.wikipedia.org/wiki/Lily_Collins",
                "pageprops": {"wikibase_item": "Q229184", "wikibase-shortdesc": "English actress"},
            }]}})
        if path.endswith("/statements"):
            return httpx.Response(200, json={"P569": _wikidata_claim({"precision": 11, "time": "+1989-03-18T00:00:00Z"})})
        if path == "/search/people":
            people = [{"person": {"id": 1, "name": "Lily Collins", "birthday": tvmaze_birthday}}]
            if ambiguity:
                people.append({"person": {"id": 2, "name": "Lily Collins", "birthday": "1995-03-18"}})
            return httpx.Response(200, json=people)
        assert path in ("/people/1/castcredits", "/people/2/castcredits")
        return httpx.Response(200, json=[{"_embedded": {"show": {"name": "Emily in Paris", "premiered": "2020-10-02"}}}])

    with httpx.Client(transport=httpx.MockTransport(metadata)) as client:
        monkeypatch.setattr(metadata_enrichment, "_get_shared_enrichment_client", lambda: client)
        credits = [{"title": "Emily in Paris (Season 1)", "year": 2020, "type": "Series"}]
        result = metadata_enrichment.resolve_person_metadata("Lily Collins", credits)
    assert bool(result.get("biography")) is (tvmaze_birthday == "1989-03-18" and not ambiguity)


def test_wikimedia_ignores_request_only_credits_and_repeated_dub_aliases(monkeypatch):
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    monkeypatch.setattr(metadata_enrichment, "_person_metadata_cache", {})

    def metadata(request):
        if request.url.path.endswith("/statements"):
            return httpx.Response(404)
        return httpx.Response(200, json=_wikimedia_profile(
            extract_html="<p>She appeared in <i>Abduction</i> (2011) and <i>Mirror Mirror</i> (2012).</p>",
        ))

    with httpx.Client(transport=httpx.MockTransport(metadata)) as client:
        monkeypatch.setattr(metadata_enrichment, "_get_shared_enrichment_client", lambda: client)
        result = metadata_enrichment.resolve_person_metadata(
            "Lily Collins", [
                {"title": "Abduction", "year": 2011, "type": "Movie"},
                {"title": "Abduction [Hindi]", "original_title": "Abduction", "year": 2011, "type": "Movie"},
            ], tmdb_title_hint={"title": "Mirror Mirror", "year": 2012, "type": "Movie"},
        )
    assert result == {}


def test_top_rated_uses_cached_broad_pool_and_retains_imdb_votes_across_routes(monkeypatch):
    eng = api.MovieBoxEngine()
    client = _api_client(monkeypatch, eng)
    monkeypatch.setattr(api.ei_v3_catalog, "index_upstream_payload_safely", lambda _: None)
    calls = []

    def post(url, *, json, **kwargs):
        calls.append((json["channelId"], json["sort"], json["page"], json["perPage"]))
        items = []
        if json["sort"] == "Rating":
            items = [
                _subject(10, "Finnish American Rag Rug Weavers", rating="10.0", votes=5),
                _subject(11, "Run Jump Play", rating="10.0", votes=None),
                _subject(12, "Unreleased", rating="10.0", releaseDate="2099-01-01"),
                _subject(13, "Bootleg [CAM]", rating="10.0"),
                _subject(14, "Unavailable", rating="10.0", hasResource=False),
                _subject(15, "Established Title (Hindi Dub)", rating="8.5", imdbId="tt101010", isDub=True),
            ]
        elif json["page"] == 3:
            items = [
                _subject(1, "Established Title", votes="35,000", imdbId="tt101010"),
                _subject(2, "Another Rated Movie", rating="7.5", votes=110_000),
            ]
        return httpx.Response(200, json={"data": {"items": items}})

    monkeypatch.setattr(eng, "_http_post", post)
    first = client.get("/api/movies", params={"sort": "Rating", "per_page": 1}).json()
    assert first["total"] == 2
    assert first["items"][0]["title"] == "Established Title"
    assert first["items"][0]["rating_count"] == 35_000
    assert any(order == "Hottest" and page == 3 for _, order, page, _ in calls)
    initial_calls = len(calls)
    for endpoint in ("/api/browse", "/api/catalogue", "/movies"):
        page = client.get(endpoint, params={"sort": "TOP_RATED", "page": 2, "per_page": 1}).json()
        assert page["items"][0]["title"] == "Another Rated Movie"
    assert len(calls) == initial_calls
    series = client.get("/api/tv-series", params={"sort": "Rating"}).json()
    assert series["filters_applied"]["channel_id"] == 2
    assert series["total"] == 2


def test_ei_top_rated_uses_vote_weighted_catalogue_eligibility():
    raw = [
        _subject(1, "Established Title", rating="8.5"),
        _subject(2, "The Dancin' Bulldogs", rating="10.0", votes=5),
        _subject(3, "Unknown votes", rating="10.0", votes=None),
        _subject(4, "Established Title (Extended Cut)", imdbId="tt101010", rating="8.4", votes=120),
    ]
    records = [v3_catalog.normalize_subject_to_catalog_record(item) for item in raw]
    assert all(records)
    assert CatalogIndexEntry.from_raw_dict(records[0].model_dump()).imdbRatingCount == 35_000
    comp = v3_composer._build_non_personalized_composition(
        "install:top-rated", records, excluded_keys=set(), consent_active=True, status="DEGRADED",
    )
    top = next(rail for rail in comp.rails if rail.strategy == "catalogue_top_rated")
    assert [item.title for item in top.items] == ["Established Title"]
    assert top.items[0].imdbRatingCount == 35_000


@pytest.mark.parametrize("model_has_partial_rail", [False, True])
@pytest.mark.parametrize("completed", [False, True])
def test_compose_backfills_eligible_rails_when_gemini_is_sparse(monkeypatch, model_has_partial_rail, completed, caplog):
    adapter = _MockAdapter()

    async def generate(model, payload):
        rails = [{
            "id": "picks", "title": "Picked for You", "strategy": "picked_for_you",
            "mediaKeys": ["moviebox:1"],
        }] if model_has_partial_rail else []
        return {"candidates": [{"content": {"parts": [{"text": json.dumps({"rails": rails})}]}}]}

    adapter.gen_handler = generate
    repo, gw, headers = _setup(monkeypatch, adapter=adapter)
    policy = gw.get_policy().model_copy(update={"streamVerificationEnabled": False})
    gw._policy_loader = lambda: policy
    client = TestClient(api.app)
    scope = client.get("/ei/v3/consent", headers=headers).json()["scopeKey"]
    repo.save_profile(scope, UserUnderstandingProfileV3(
        scopeKey=scope, profileVersion=1, dirty=False, longTermInterests={"thriller": 1.8}
    ))
    records = [v3_catalog.normalize_subject_to_catalog_record(
        _subject(i, f"Thriller Title {i}", genre="Thriller", popularity=1000-i)
    ) for i in range(1, 81)]
    repo.upsert_catalog_records(records)
    caplog.set_level("INFO", logger="laterbox_ei.v3_routes")
    resp = client.post("/ei/v3/compose", headers=headers, json={
        "refresh": True, "completedKeys": ["moviebox:80"] if completed else [],
        "watchHistoryKeys": ["moviebox:80"],
    })
    assert resp.status_code == 200
    comp = resp.json()["composition"]
    assert comp["personalized"]
    rails = {r["strategy"]: r for r in comp["rails"]}
    expected = {"picked_for_you", "discover_something_new", "trending_in_interests"}
    if completed:
        expected.add("because_you_enjoyed")
    assert set(rails) == expected
    assert all(len(rail["items"]) >= 4 for rail in rails.values())
    if completed:
        assert rails["because_you_enjoyed"]["anchorMediaKey"] == "moviebox:80"
    keys = [item["mediaKey"] for rail in rails.values() for item in rail["items"]]
    assert len(keys) == len(set(keys))
    assert "moviebox:80" not in keys
    diagnostic = next(record for record in caplog.records if hasattr(record, "rail_strategy_counts"))
    assert diagnostic.rail_strategy_counts == dict.fromkeys(expected, 1)


def test_imdb_vote_count_survives_existing_catalogue_record_refresh(monkeypatch):
    repo, _, _ = _setup(monkeypatch)
    raw = _subject(314, "Existing Catalog Title")
    original = v3_catalog.normalize_subject_to_catalog_record({**raw, "imdbRatingCount": None})
    refreshed = v3_catalog.normalize_subject_to_catalog_record(raw)
    assert original.metadataVersion == refreshed.metadataVersion
    repo.upsert_catalog_records([original])
    assert repo.upsert_catalog_records([refreshed]) == 1
    assert repo.resolve_catalog_record(original.mediaKey).imdbRatingCount == 35_000
    assert api._project_home_subject(raw)["rating_count"] == 35_000


def test_health_exposes_packaged_deploy_revision(monkeypatch):
    sha = "a" * 40
    monkeypatch.setattr(api, "_RELEASE_REVISION", sha)
    response = TestClient(api.app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["x-laterbox-revision"] == sha


def test_ei_degraded_top_rated_reuses_warm_browse_pool_until_index_is_refreshed(monkeypatch):
    eng = api.MovieBoxEngine()
    client = _api_client(monkeypatch, eng)
    monkeypatch.setattr(v3_catalog, "index_upstream_payload_safely", lambda _: None)
    monkeypatch.setattr(eng, "_http_post", lambda url, **kwargs: httpx.Response(200, json={"data": {"items": [
        _subject(314, "Established Browse Title"),
        _subject(315, "Five-vote Browse Title", rating="10.0", votes=5),
    ]}}))
    assert client.get("/api/movies", params={"sort": "Rating"}).status_code == 200
    repo, _, _ = _setup(monkeypatch)
    original = v3_catalog.normalize_subject_to_catalog_record(_subject(314, "Established Browse Title", votes=None))
    repo.upsert_catalog_records([original])
    assert repo.resolve_catalog_record(original.mediaKey).imdbRatingCount is None

    pool = v3_catalog.get_top_rated_catalog_records(repo, None, set())
    assert [item.title for item in pool] == ["Established Browse Title"]
    assert pool[0].imdbRatingCount == 35_000
    assert v3_catalog.get_top_rated_catalog_records(repo, None, {original.canonicalId}) == []
    repo.record_provider_stream_outcome("moviebox", "314", playable=False, transient=False)
    assert v3_catalog.get_top_rated_catalog_records(repo, None, set()) == []
