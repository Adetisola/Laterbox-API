import httpx
from fastapi.testclient import TestClient

import api
import metadata_enrichment


def test_episode_metadata_prefers_tmdb_by_imdb_id_and_caches(monkeypatch):
    metadata_enrichment.clear_caches()
    monkeypatch.setenv("TMDB_API_KEY", "test_v3_key")
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "/find/tt0903747" in str(request.url):
            assert "external_source=imdb_id" in str(request.url)
            assert "api_key=test_v3_key" in str(request.url)
            return httpx.Response(200, json={"tv_results": [{"id": 1396}]})
        if "/tv/1396/season/1" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "episodes": [
                        {
                            "episode_number": 1,
                            "name": "Pilot",
                            "overview": "Walter White turns to cooking.",
                            "runtime": 58,
                            "air_date": "2008-01-20",
                            "still_path": "/still1.jpg",
                        },
                        {
                            "episode_number": 2,
                            "name": "Cat's in the Bag...",
                            "overview": "Walt and Jesse clean up.",
                            "runtime": 48,
                            "air_date": "2008-01-27",
                            "still_path": None,
                        },
                    ]
                },
            )
        if "api.tvmaze.com/lookup/shows" in str(request.url):
            return httpx.Response(200, json={"id": 169})
        if "api.tvmaze.com/shows/169/episodes" in str(request.url):
            return httpx.Response(
                200,
                json=[
                    {
                        "season": 1,
                        "number": 2,
                        "name": "Cat's in the Bag...",
                        "summary": "<p>Fallback still.</p>",
                        "runtime": 48,
                        "airdate": "2008-01-27",
                        "image": {"medium": "https://tvmaze.example/ep2.jpg"},
                    }
                ],
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    res1 = metadata_enrichment.resolve_season_episode_metadata(
        subject_id="6207982430134357800",
        season=1,
        imdb_id="TT0903747",
        http_client_factory=lambda: httpx.Client(transport=transport),
    )
    assert res1["source"] == "tmdb"
    assert res1["imdb_id"] == "tt0903747"
    assert len(res1["episodes"]) == 2
    assert res1["episodes"][0]["still_url"] == "https://image.tmdb.org/t/p/w500/still1.jpg"
    assert res1["episodes"][0]["title"] == "Pilot"
    assert res1["episodes"][0]["runtime_minutes"] == 58
    # Episode 2 had no TMDB still_path, filled cleanly from TVMaze
    assert res1["episodes"][1]["still_url"] == "https://tvmaze.example/ep2.jpg"

    call_count_after_first = len(calls)
    res2 = metadata_enrichment.resolve_season_episode_metadata(
        subject_id="6207982430134357800",
        season=1,
        imdb_id="tt0903747",
        http_client_factory=lambda: httpx.Client(transport=transport),
    )
    assert len(calls) == call_count_after_first
    assert res2 == res1


def test_episode_metadata_falls_back_to_tvmaze_when_tmdb_unset(monkeypatch):
    metadata_enrichment.clear_caches()
    monkeypatch.delenv("TMDB_API_KEY", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.tvmaze.com/lookup/shows" in str(request.url):
            assert request.url.params.get("imdb") == "tt11280740"
            return httpx.Response(200, json={"id": 44933})
        if "api.tvmaze.com/shows/44933/episodes" in str(request.url):
            return httpx.Response(
                200,
                json=[
                    {
                        "season": 1,
                        "number": 1,
                        "name": "Good News About Hell",
                        "summary": "<p>Mark leads a team at <b>Lumon</b>.</p>",
                        "runtime": 57,
                        "airdate": "2022-02-18",
                        "image": {"medium": "https://tvmaze.example/sev_s1e1.jpg"},
                    },
                    {
                        "season": 2,
                        "number": 1,
                        "name": "Hello, Ms. Cobel",
                        "summary": "<p>Season 2 opener.</p>",
                        "runtime": 49,
                        "airdate": "2025-01-17",
                        "image": {"medium": "https://tvmaze.example/sev_s2e1.jpg"},
                    },
                ],
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    res = metadata_enrichment.resolve_season_episode_metadata(
        subject_id="sev123",
        season=1,
        imdb_id="tt11280740",
        http_client_factory=lambda: httpx.Client(transport=transport),
    )
    assert res["source"] == "tvmaze"
    assert len(res["episodes"]) == 1
    assert res["episodes"][0]["title"] == "Good News About Hell"
    assert res["episodes"][0]["overview"] == "Mark leads a team at Lumon."
    assert res["episodes"][0]["still_url"] == "https://tvmaze.example/sev_s1e1.jpg"


def test_episode_metadata_rejects_invalid_or_missing_imdb_id_without_title_search():
    metadata_enrichment.clear_caches()
    res = metadata_enrichment.resolve_season_episode_metadata(
        subject_id="no_imdb",
        season=1,
        imdb_id="not-an-imdb-id",
    )
    assert res["imdb_id"] is None
    assert res["episodes"] == []


def test_episode_metadata_endpoint_resolves_imdb_from_details_when_omitted(monkeypatch):
    metadata_enrichment.clear_caches()
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        eng = api.MovieBoxEngine.get_instance()
        monkeypatch.setattr(eng, "get_details", lambda sid: {"subject_id": sid, "imdb_id": "tt0903747"})
        monkeypatch.setattr(
            metadata_enrichment,
            "resolve_season_episode_metadata",
            lambda subject_id, season, imdb_id=None: {
                "subject_id": subject_id,
                "season": season,
                "imdb_id": imdb_id,
                "source": "tmdb",
                "episodes": [{"season": season, "episode": 1, "still_url": "https://img/s1e1.jpg"}],
            },
        )
        client = TestClient(api.app)
        resp = client.get("/episodes/6207982430134357800/metadata?se=2")
        assert resp.status_code == 200
        body = resp.json()
        assert body["season"] == 2
        assert body["imdb_id"] == "tt0903747"
        assert body["episodes"][0]["still_url"] == "https://img/s1e1.jpg"
    finally:
        api.MovieBoxEngine.reset_instance()
