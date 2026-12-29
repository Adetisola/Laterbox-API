"""Round 3 proactive backend UX quality tests.

Covers:
1. Humanized EI v3 hero pick reasoning (no raw genre:/industry:/original_language: leaks)
   and non-empty reasoning on non-personalized rails.
2. In-memory reactionCounts aggregation in admin EI overview (zero extra Firestore reads).
3. Search query normalization (whitespace collapse, smart quotes, empty short-circuit).
4. Accurate Instagram 5xx detail and Spotify non-track unsupported reason + human message.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from ei.v3_composer import _build_non_personalized_composition, _humanize_dimension_label
from ei.v3_models import CatalogRecordV3, EiV3Event


def test_humanize_dimension_label_strips_internal_prefixes():
    assert _humanize_dimension_label("genre:Sci-Fi") == "Sci-Fi"
    assert _humanize_dimension_label("industry:K_DRAMA") == "K-Drama"
    assert _humanize_dimension_label("industry:J_ANIME") == "Anime"
    assert _humanize_dimension_label("original_language:Korean") == "Korean"
    assert _humanize_dimension_label("theme:time_travel") == "Time Travel"
    assert _humanize_dimension_label("creator:Christopher Nolan") == "Christopher Nolan"
    assert _humanize_dimension_label("") == ""


def test_non_personalized_rails_include_concise_reasoning():
    records = [
        CatalogRecordV3(
            mediaKey=f"movie:{i}",
            canonicalId=f"movie:{i}",
            titleId=str(i),
            providerId="moviebox",
            title=f"Sample Film {i}",
            format="MOVIE",
            popularityScore=float(100 - i),
            imdbRating=8.2,
            imdbRatingCount=4_000,
            releaseDate="2025-05-01",
        )
        for i in range(1, 25)
    ]
    comp = _build_non_personalized_composition(
        "anon:test",
        records,
        excluded_keys=set(),
        consent_active=False,
    )
    assert len(comp.rails) == 3
    for rail in comp.rails:
        assert rail.reasoning.strip() != ""


def test_search_query_normalization_and_empty_short_circuit():
    import api

    assert api.MovieBoxEngine._normalize_search_query("   Dune   Part\tTwo  ") == "Dune Part Two"
    assert api.MovieBoxEngine._normalize_search_query("  \u201cSpider\u2019s\u201d  ") == '"Spider\'s"'
    assert api.MovieBoxEngine._normalize_search_query("     ") == ""

    fake_engine = MagicMock()
    with (
        patch.object(api, "_get_engine", return_value=fake_engine),
        patch.object(api.security, "require_api_auth", return_value=None),
    ):
        app_client = TestClient(api.app)
        api.app.dependency_overrides[api.security.require_api_auth] = lambda: None
        try:
            resp = app_client.get("/search", params={"q": "   "})
            assert resp.status_code == 200
            assert resp.json() == {"query": "", "page": 1, "results": []}
            fake_engine.search.assert_not_called()

            resp_sug = app_client.get("/search/suggest", params={"q": "   "})
            assert resp_sug.status_code == 200
            assert resp_sug.json() == {"suggestions": []}
        finally:
            api.app.dependency_overrides.pop(api.security.require_api_auth, None)


def test_admin_overview_includes_in_memory_reaction_counts():
    import ei.routes as ei_routes
    from ei.v3_repository import EiV3Repository

    repo = EiV3Repository()
    repo._events_by_scope["user:u1"] = {
        "evt_001": EiV3Event(eventId="evt_001", createdAtMs=1700000001000, signalType="TITLE_LIKE", targetKey="movie:1"),
        "evt_002": EiV3Event(eventId="evt_002", createdAtMs=1700000002000, signalType="EPISODE_LIKE", targetKey="series:2:s1:e3", seasonNumber=1, episodeNumber=3),
        "evt_003": EiV3Event(eventId="evt_003", createdAtMs=1700000003000, signalType="EPISODE_DISLIKE", targetKey="series:2:s1:e4", seasonNumber=1, episodeNumber=4),
    }
    repo._events_by_scope["user:u2"] = {
        "evt_004": EiV3Event(eventId="evt_004", createdAtMs=1700000004000, signalType="TITLE_DISLIKE", targetKey="movie:9"),
    }

    with (
        patch("ei.v3_repository.get_ei_v3_repository", return_value=repo),
        patch.object(ei_routes, "get_ei_repository", return_value=MagicMock(get_operational_stats=lambda: {})),
        patch.object(ei_routes, "get_model_gateway", return_value=MagicMock(get_metrics_snapshot=lambda: {})),
    ):
        payload = ei_routes.get_admin_ei_overview(refresh=1, _=MagicMock())
    counts = payload["experienceIntelligenceV3"]["reactionCounts"]
    assert counts == {
        "titleLikes": 1,
        "titleDislikes": 1,
        "episodeLikes": 1,
        "episodeDislikes": 1,
        "dismissals": 0,
        "unhides": 0,
        "reactionsCleared": 0,
        "total": 4,
        "scopesWithReactions": 2,
    }


def test_inbox_resolver_spotify_non_track_and_instagram_5xx():
    import api
    import inbox_resolver

    api.app.dependency_overrides[inbox_resolver.security.require_api_auth] = lambda: None
    try:
        app_client = TestClient(api.app)

        fake_head_resp = SimpleNamespace(status_code=200, url="https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M")
        fake_client = MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.__exit__.return_value = False
        fake_client.head.return_value = fake_head_resp
        fake_hx = SimpleNamespace(Client=lambda **kwargs: fake_client, TimeoutException=TimeoutError)

        with patch.object(inbox_resolver, "_get_httpx", return_value=fake_hx), patch.object(
            inbox_resolver, "_is_public_global_host", return_value=True,
        ):
            resp = app_client.post(
                "/api/inbox/resolve/spotify",
                json={"url": "https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["type"] == "unsupported"
            assert body["reason"] == "unsupported_spotify_url"
            assert "track" in body["message"].lower()

        fake_ig_resp = SimpleNamespace(status_code=503, text="Service Unavailable")
        fake_ig_client = MagicMock()
        fake_ig_client.__enter__.return_value = fake_ig_client
        fake_ig_client.__exit__.return_value = False
        fake_ig_client.get.return_value = fake_ig_resp
        fake_ig_hx = SimpleNamespace(Client=lambda **kwargs: fake_ig_client, TimeoutException=TimeoutError)

        with patch.object(inbox_resolver, "_get_httpx", return_value=fake_ig_hx):
            ig_resp = app_client.post(
                "/api/inbox/resolve/instagram",
                json={"url": "https://www.instagram.com/reel/C1234567890/"},
            )
            assert ig_resp.status_code == 502
            assert ig_resp.json()["detail"] == "Upstream resolution unavailable"
    finally:
        api.app.dependency_overrides.pop(inbox_resolver.security.require_api_auth, None)
