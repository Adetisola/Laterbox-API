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
