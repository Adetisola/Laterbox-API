"""Tests for strict TMDB movie runtime enrichment, ambiguity rejection, and /detail + batch endpoints."""

from __future__ import annotations

import httpx
from fastapi.testclient import TestClient

import api
import metadata_enrichment


def test_movie_runtime_enrichment_uses_imdb_id_and_caches(monkeypatch):
    metadata_enrichment.clear_caches()
    monkeypatch.setenv("TMDB_API_KEY", "test_v3_key")
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "/find/tt15239678" in str(request.url):
            return httpx.Response(200, json={"movie_results": [{"id": 693134}]})
        if "/movie/693134" in str(request.url):
            return httpx.Response(200, json={"id": 693134, "runtime": 166})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    rt1 = metadata_enrichment.resolve_movie_runtime_minutes(
        subject_id="mb_dune2",
        title="Dune: Part Two",
        release_year=2024,
        imdb_id="TT15239678",
        kind="movie",
        http_client_factory=lambda: httpx.Client(transport=transport),
    )
    assert rt1 == 166
    call_count = len(calls)

    # Cached hit makes zero extra network calls
    rt2 = metadata_enrichment.resolve_movie_runtime_minutes(
        subject_id="mb_dune2",
        title="Dune: Part Two",
        release_year=2024,
        imdb_id="tt15239678",
        kind="movie",
        http_client_factory=lambda: httpx.Client(transport=transport),
    )
    assert rt2 == 166
    assert len(calls) == call_count


def test_movie_runtime_enrichment_strict_title_year_rejects_ambiguous_or_series(monkeypatch):
    metadata_enrichment.clear_caches()
    monkeypatch.setenv("TMDB_API_KEY", "test_v3_key")

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/search/movie" in url and "Ambiguous" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"id": 101, "title": "Ambiguous", "release_date": "2020-01-01"},
                        {"id": 102, "title": "Ambiguous", "release_date": "2020-08-12"},
                    ]
                },
            )
        if "/search/movie" in url and "Unique" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"id": 201, "title": "Unique Film", "release_date": "2023-05-10"},
                        {"id": 202, "title": "Unique Film", "release_date": "1999-05-10"},
                    ]
                },
            )
        if "/movie/201" in url:
            return httpx.Response(200, json={"id": 201, "runtime": 114})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    # Two exact title+year candidates -> rejected as ambiguous
    ambiguous = metadata_enrichment.resolve_movie_runtime_minutes(
        subject_id="amb1",
        title="Ambiguous",
        release_year=2020,
        kind="movie",
        http_client_factory=lambda: httpx.Client(transport=transport),
    )
    assert ambiguous is None

    # No release year -> rejected (never title-only)
    no_year = metadata_enrichment.resolve_movie_runtime_minutes(
        subject_id="noyear1",
        title="Unique Film",
        release_year=None,
        kind="movie",
        http_client_factory=lambda: httpx.Client(transport=transport),
    )
    assert no_year is None

    # TV series -> never returns movie runtime
    series_rt = metadata_enrichment.resolve_movie_runtime_minutes(
        subject_id="tv1",
        title="Unique Film",
        release_year=2023,
        kind="tv_series",
        http_client_factory=lambda: httpx.Client(transport=transport),
    )
    assert series_rt is None

    # Single unambiguous exact title + exact year -> accepted
    unique = metadata_enrichment.resolve_movie_runtime_minutes(
        subject_id="uniq1",
        title="Unique Film",
        release_year=2023,
        kind="movie",
        http_client_factory=lambda: httpx.Client(transport=transport),
    )
    assert unique == 114


def test_movie_runtime_enrichment_ignores_invalid_values(monkeypatch):
    metadata_enrichment.clear_caches()
    monkeypatch.setenv("TMDB_API_KEY", "test_v3_key")

    def handler(request: httpx.Request) -> httpx.Response:
        if "/movie/900" in str(request.url):
            return httpx.Response(200, json={"id": 900, "runtime": 0})
        if "/movie/901" in str(request.url):
            return httpx.Response(200, json={"id": 901, "runtime": -40})
        if "/movie/902" in str(request.url):
            return httpx.Response(200, json={"id": 902, "runtime": 9999})
        return httpx.Response(500)

    transport = httpx.MockTransport(handler)
    assert (
        metadata_enrichment.resolve_movie_runtime_minutes(
            subject_id="bad0", tmdb_id=900, kind="movie", http_client_factory=lambda: httpx.Client(transport=transport)
        )
        is None
    )
    assert (
        metadata_enrichment.resolve_movie_runtime_minutes(
            subject_id="badneg", tmdb_id=901, kind="movie", http_client_factory=lambda: httpx.Client(transport=transport)
        )
        is None
    )
    assert (
        metadata_enrichment.resolve_movie_runtime_minutes(
            subject_id="badhuge", tmdb_id=902, kind="movie", http_client_factory=lambda: httpx.Client(transport=transport)
        )
        is None
    )


def test_movie_runtimes_endpoint_and_detail_enrichment_with_auth(monkeypatch):
    metadata_enrichment.clear_caches()
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.setenv("MOVIEBOX_API_KEY", "secret-api-key")
        monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")
        eng = api.MovieBoxEngine.get_instance()
        monkeypatch.setattr(
            eng,
            "get_details",
            lambda sid: {
                "subject_id": sid,
                "subject_type": 1,
                "title": "Dune: Part Two",
                "release_date": "2024-03-01",
                "imdb_id": "tt15239678",
                "duration": None,
            },
        )
        monkeypatch.setattr(
            metadata_enrichment,
            "resolve_movie_runtime_minutes",
            lambda **kwargs: 166 if kwargs.get("imdb_id") == "tt15239678" else None,
        )
        monkeypatch.setattr(
            metadata_enrichment,
            "resolve_movie_runtimes_batch",
            lambda items, max_items=20: {it["subject_id"]: (142 if it["kind"] == "movie" else None) for it in items},
        )

        client = TestClient(api.app)

        # Unauthenticated requests must be rejected
        assert client.post("/movies/metadata/runtimes", json={"items": [{"subject_id": "m1"}]}).status_code == 401

        detail_resp = client.get("/detail/12345", headers={"X-API-Key": "secret-api-key"})
        assert detail_resp.status_code == 200
        assert detail_resp.json()["runtime_minutes"] == 166
        assert detail_resp.json()["duration"] == 166 * 60

        batch_resp = client.post(
            "/movies/metadata/runtimes",
            headers={"X-API-Key": "secret-api-key"},
            json={
                "items": [
                    {"subject_id": "m1", "title": "Alpha", "release_year": 2024, "kind": "movie"},
                    {"subject_id": "s1", "title": "Beta Show", "release_year": 2024, "kind": "tv_series"},
                ]
            },
        )
        assert batch_resp.status_code == 200
        assert batch_resp.json()["runtimes"] == {"m1": 142, "s1": None}
    finally:
        api.MovieBoxEngine.reset_instance()
