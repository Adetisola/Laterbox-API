from fastapi.testclient import TestClient

import api


class _FakeEngine:
    def get_details(self, subject_id: str):
        return {
            "subject_id": subject_id,
            "subject_type": 1,
            "title": "Dune: Part Two",
            "description": "Paul Atreides unites with the Fremen.",
            "cover": "https://pbcdnw.aoneroom.com/posters/dune2.jpg",
            "cover_width": 800,
            "cover_height": 1200,
            "release_date": "2024-03-01",
            "imdb_rating": "8.5",
            "genre": "Sci-Fi, Adventure",
            "streams": [{"url": "https://secret-stream.invalid/video.mp4"}],
            "cookies": {"session": "secret"},
        }


def test_share_metadata_requires_configured_key_and_isolates_appcheck(monkeypatch):
    monkeypatch.delenv("LATERBOX_SHARE_METADATA_KEY", raising=False)
    monkeypatch.setattr(api, "_get_engine", lambda: _FakeEngine())
    client = TestClient(api.app)

    res = client.get("/share/v1/title/9988")
    assert res.status_code == 503

    monkeypatch.setenv("LATERBOX_SHARE_METADATA_KEY", "share-secret-123")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "1")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "0")
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "123456789")

    # Wrong or missing header rejected
    assert client.get("/share/v1/title/9988").status_code == 401
    assert client.get("/share/v1/title/9988", headers={"X-Laterbox-Share-Key": "wrong"}).status_code == 401

    # Valid server-to-server share key succeeds and returns ONLY safe metadata
    ok = client.get("/share/v1/title/9988", headers={"X-Laterbox-Share-Key": "share-secret-123"})
    assert ok.status_code == 200
    body = ok.json()
    assert body["title"] == "Dune: Part Two"
    assert body["cover"] == "https://pbcdnw.aoneroom.com/posters/dune2.jpg"
    assert body["release_date"] == "2024-03-01"
    assert "streams" not in body
    assert "cookies" not in body

    # Android /detail/{id} continues enforcing App Check strictly
    detail_res = client.get("/detail/9988", headers={"X-Laterbox-Share-Key": "share-secret-123"})
    assert detail_res.status_code == 401


def test_share_metadata_includes_stills_and_resolves_catalog_tmdb_canonical(monkeypatch):
    from ei.v3_models import CatalogRecordV3
    import ei.v3_repository as ei_v3_repo

    repo = ei_v3_repo.EiV3Repository()
    repo.upsert_catalog_records(
        [
            CatalogRecordV3(
                canonicalId="canon_interstellar",
                mediaKey="moviebox:5566",
                providerId="moviebox",
                titleId="5566",
                tmdbId="157336",
                title="Interstellar",
                synopsis="Explorers travel through a wormhole in space.",
                genres=["Sci-Fi", "Drama"],
                posterUrl="https://image.tmdb.org/t/p/w780/gEU2QniE6E77NI6lCU6MxlNBvIx.jpg",
                backdropUrl="https://image.tmdb.org/t/p/w1280/xu9zaAevzQ5nnrsXN6JcahLnG4i.jpg",
                releaseDate="2014-11-05",
                imdbRating=8.7,
                contentType="movie",
            )
        ]
    )
    monkeypatch.setattr(ei_v3_repo, "get_ei_v3_repository", lambda: repo)

    class _StillEngine:
        def get_details(self, subject_id: str):
            if subject_id == "5566":
                return {
                    "subject_id": subject_id,
                    "subject_type": 1,
                    "title": "Interstellar",
                    "description": "Explorers travel through a wormhole.",
                    "cover": None,
                    "stills": {"url": "https://pbcdnw.aoneroom.com/stills/interstellar.jpg"},
                    "release_date": "2014-11-05",
                    "imdb_rating": "8.7",
                    "genre": "Sci-Fi",
                }
            return None

    monkeypatch.setenv("LATERBOX_SHARE_METADATA_KEY", "share-secret-123")
    monkeypatch.setattr(api, "_get_engine", lambda: _StillEngine())
    client = TestClient(api.app)

    stills_res = client.get("/share/v1/title/5566", headers={"X-Laterbox-Share-Key": "share-secret-123"})
    assert stills_res.status_code == 200
    assert stills_res.json()["stills"]["url"] == "https://pbcdnw.aoneroom.com/stills/interstellar.jpg"

    tmdb_res = client.get(
        "/share/v1/title/157336?provider=tmdb&kind=movie",
        headers={"X-Laterbox-Share-Key": "share-secret-123"},
    )
    assert tmdb_res.status_code == 200
    assert tmdb_res.json()["title"] == "Interstellar"
    assert tmdb_res.json()["cover"].startswith("https://image.tmdb.org/")

    canon_res = client.get(
        "/share/v1/title/canon_interstellar?provider=canonical",
        headers={"X-Laterbox-Share-Key": "share-secret-123"},
    )
    assert canon_res.status_code == 200
    assert canon_res.json()["title"] == "Interstellar"
