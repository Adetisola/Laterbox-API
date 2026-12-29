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
