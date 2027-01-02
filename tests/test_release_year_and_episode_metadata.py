import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import api
import metadata_enrichment


def test_extract_valid_release_year_handles_iso_non_iso_and_rejects_two_digit():
    assert api._extract_valid_release_year("2024-03-01") == "2024"
    assert api._extract_valid_release_year("2006-10-01", "06") == "2006"
    assert api._extract_valid_release_year("24-03-2024", "24") == "2024"
    assert api._extract_valid_release_year("10/01/2006", "06") == "2006"
    assert api._extract_valid_release_year(None, 2024) == "2024"
    assert api._extract_valid_release_year(None, "1999") == "1999"

    # Must NEVER emit two-digit or malformed slices
    assert api._extract_valid_release_year("24") is None
    assert api._extract_valid_release_year("06") is None
    assert api._extract_valid_release_year("0024-01-01") is None
    assert api._extract_valid_release_year("03/24/24") is None
    assert api._extract_valid_release_year(None, "24") is None
    assert api._extract_valid_release_year(None, True) is None
    assert api._extract_valid_release_year("") is None
    assert api._extract_valid_release_year(None) is None


def test_episode_metadata_endpoint_does_not_cache_empty_payload(monkeypatch):
    from fastapi import Response

    monkeypatch.setattr(
        metadata_enrichment,
        "resolve_season_episode_metadata",
        lambda subject_id, season, imdb_id=None: {
            "subject_id": subject_id,
            "season": season,
            "imdb_id": imdb_id,
            "source": None,
            "episodes": [],
        },
    )

    resp_empty = Response()
    body = api.get_episode_metadata(
        subject_id="12345",
        response=resp_empty,
        se=1,
        imdb_id="tt0773262",
    )
    assert body["episodes"] == []
    assert resp_empty.headers["Cache-Control"] == "no-store"

    monkeypatch.setattr(
        metadata_enrichment,
        "resolve_season_episode_metadata",
        lambda subject_id, season, imdb_id=None: {
            "subject_id": subject_id,
            "season": season,
            "imdb_id": imdb_id,
            "source": "tmdb",
            "episodes": [{"season": 1, "episode": 1, "title": "Dexter"}],
        },
    )
    resp_ok = Response()
    body_ok = api.get_episode_metadata(
        subject_id="12345",
        response=resp_ok,
        se=1,
        imdb_id="tt0773262",
    )
    assert len(body_ok["episodes"]) == 1
    assert "max-age=60" in resp_ok.headers["Cache-Control"]


def test_metadata_enrichment_skips_miss_cache_when_upstream_errored(monkeypatch):
    metadata_enrichment._episode_cache.clear()
    monkeypatch.setenv("TMDB_API_KEY", "test-key")

    call_count = {"tmdb": 0}

    def failing_tmdb(client, imdb_id, season, api_key):
        call_count["tmdb"] += 1
        if call_count["tmdb"] == 1:
            raise RuntimeError("transient timeout")
        return {
            1: {
                "season": season,
                "episode": 1,
                "title": "Dexter",
                "overview": "Pilot",
                "runtime_minutes": 53,
                "air_date": "2006-10-01",
                "still_url": "https://image.tmdb.org/t/p/w500/still.jpg",
                "source": "tmdb",
            }
        }

    def failing_tvmaze(client, imdb_id, season):
        raise RuntimeError("transient tvmaze failure")

    monkeypatch.setattr(metadata_enrichment, "_fetch_tmdb_season_episodes", failing_tmdb)
    monkeypatch.setattr(metadata_enrichment, "_fetch_tvmaze_season_episodes", failing_tvmaze)

    class _DummyClient:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    first = metadata_enrichment.resolve_season_episode_metadata(
        subject_id="999",
        season=1,
        imdb_id="tt0773262",
        http_client_factory=lambda: _DummyClient(),
    )
    assert first["episodes"] == []

    # Second call must retry (not return a cached empty miss from the transient failure)
    second = metadata_enrichment.resolve_season_episode_metadata(
        subject_id="999",
        season=1,
        imdb_id="tt0773262",
        http_client_factory=lambda: _DummyClient(),
    )
    assert len(second["episodes"]) == 1
    assert second["episodes"][0]["title"] == "Dexter"
