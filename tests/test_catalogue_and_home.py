from fastapi.testclient import TestClient

import api


class _RecordingResponse:
    def __init__(self, status_code=200, json_data=None):
        self.status_code = status_code
        self._json = json_data if json_data is not None else {}

    def json(self):
        return self._json


def test_movies_and_tv_series_send_verified_top_level_filters(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        eng = api.MovieBoxEngine.get_instance()
        captured_posts = []

        class _FilterSession:
            def post(self, url, headers=None, json=None, timeout=None):
                captured_posts.append((url, json))
                return _RecordingResponse(
                    status_code=200,
                    json_data={
                        "data": {
                            "pager": {"totalCount": 1},
                            "items": [
                                {
                                    "title": "Sample Title",
                                    "subjectId": 123456,
                                    "subjectType": json["channelId"],
                                    "detailPath": "sample-title",
                                    "cover": {"url": "https://cdn.example/c.jpg", "width": 400, "height": 600},
                                    "imdbRatingValue": "8.4",
                                    "releaseDate": "2024-05-01",
                                    "genre": "Action,Drama",
                                    "countryName": "Korea",
                                }
                            ],
                        }
                    },
                )

        monkeypatch.setattr(eng, "_create_session", lambda: _FilterSession())
        eng.reset_session()
        client = TestClient(api.app)

        r_movies = client.get("/movies?page=2&per_page=12&sort=POPULAR&genre=action&country=United%20States&year=2024")
        assert r_movies.status_code == 200
        body = r_movies.json()
        assert body["filters_applied"] == {
            "channel_id": 1,
            "sort": "Hottest",
            "genre": "Action",
            "country": "United States",
            "year": "2024",
            "classify": None,
        }
        assert captured_posts[-1][1] == {
            "channelId": 1,
            "sort": "Hottest",
            "page": 2,
            "perPage": 12,
            "genre": "Action",
            "country": "United States",
            "year": "2024",
        }
        assert body["items"][0]["subject_id"] == "123456"
        assert body["items"][0]["genre"] == "Action,Drama"
        assert body["items"][0]["country"] == "Korea"
        assert body["items"][0]["release_date"] == "2024-05-01"
        assert body["items"][0]["duration"] is None
        assert body["items"][0]["language"] is None

        # K-Drama normalization + TV channelId=2
        r_tv = client.get("/tv-series?sort=TOP_RATED&genre=Drama&country=South%20Korea&classify=hindi%20dub")
        assert r_tv.status_code == 200
        assert captured_posts[-1][1] == {
            "channelId": 2,
            "sort": "Rating",
            "page": 1,
            "perPage": 24,
            "genre": "Drama",
            "country": "Korea",
            "classify": "Hindi dub",
        }

        # Western + Hottest quirk automatically falls back to ForYou
        r_western = client.get("/movies?sort=Hottest&genre=Western")
        assert r_western.status_code == 200
        assert captured_posts[-1][1]["sort"] == "ForYou"
        assert captured_posts[-1][1]["genre"] == "Western"
    finally:
        api.MovieBoxEngine.reset_instance()


def test_catalogue_rejects_unverified_or_free_text_filters(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        client = TestClient(api.app)

        assert client.get("/movies?genre=Fantasy").status_code == 400
        assert client.get("/movies?country=Atlantis").status_code == 400
        assert client.get("/movies?year=2020_2025").status_code == 400
        assert client.get("/movies?sort=RANDOM").status_code == 400
        assert client.get("/tv-series?classify=Pirated").status_code == 400
    finally:
        api.MovieBoxEngine.reset_instance()


def test_home_excludes_sports_promo_filters_short_tv_and_supports_kind_filter(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        eng = api.MovieBoxEngine.get_instance()

        raw_home = {
            "code": 0,
            "message": "ok",
            "data": {
                "operatingList": [
                    {
                        "type": "BANNER",
                        "opId": "banner_1",
                        "banner": {
                            "items": [
                                {
                                    "subjectId": 0,
                                    "subjectType": 0,
                                    "title": "Get FREE Premium!",
                                    "url": "https://activity.aoneroom.com/promo",
                                },
                                {
                                    "subjectId": "111",
                                    "subjectType": 1,
                                    "title": "Movie Banner",
                                    "url": "",
                                    "subject": {"subjectId": "111", "subjectType": 1, "title": "Movie Banner"},
                                },
                                {
                                    "subjectId": "222",
                                    "subjectType": 2,
                                    "title": "Series Banner",
                                    "url": "",
                                    "subject": {"subjectId": "222", "subjectType": 2, "title": "Series Banner"},
                                },
                            ]
                        },
                    },
                    {
                        "type": "SPORT_LIVE",
                        "title": "Football Live",
                        "subjects": [{"subjectId": "999", "subjectType": 9, "title": "Live Match"}],
                    },
                    {
                        "type": "FILTER",
                        "title": "Categories",
                        "filters": [{"title": "Action"}],
                    },
                    {
                        "type": "SUBJECTS_MOVIE",
                        "title": "Hot Short TV",
                        "subjects": [{"subjectId": "777", "subjectType": 7, "title": "Short Drama"}],
                    },
                    {
                        "type": "SUBJECTS_MOVIE",
                        "title": "Trending Now",
                        "subjects": [
                            {"subjectId": "333", "subjectType": 1, "title": "Hit Movie"},
                            {"subjectId": "444", "subjectType": 2, "title": "Hit Show"},
                            {"subjectId": "778", "subjectType": 7, "title": "Leaked Short"},
                        ],
                    },
                    {
                        "type": "APPOINTMENT_LIST",
                        "title": "Coming Soon",
                        "subjects": [{"subjectId": "555", "subjectType": 1, "title": "Upcoming Film"}],
                    },
                ]
            },
        }

        class _HomeSession:
            def get(self, url, headers=None, timeout=None):
                return _RecordingResponse(status_code=200, json_data=raw_home)

        monkeypatch.setattr(eng, "_create_session", lambda: _HomeSession())
        eng.reset_session()
        client = TestClient(api.app)

        all_resp = client.get("/home")
        assert all_resp.status_code == 200
        ops = all_resp.json()["data"]["operatingList"]
        assert [op["type"] for op in ops] == ["BANNER", "SUBJECTS_MOVIE", "APPOINTMENT_LIST"]
        assert ops[0]["section_kind"] == "banner"
        assert [b["subjectId"] for b in ops[0]["banner"]["items"]] == ["111", "222"]
        assert [s["subjectId"] for s in ops[1]["subjects"]] == ["333", "444"]
        assert ops[1]["section_kind"] == "rail"
        assert ops[2]["section_kind"] == "upcoming"
        assert "Western" in all_resp.json()["data"]["genres"]
        assert "Fantasy" not in all_resp.json()["data"]["genres"]

        tv_resp = client.get("/home?kind=tv")
        assert tv_resp.status_code == 200
        tv_ops = tv_resp.json()["data"]["operatingList"]
        assert [op["type"] for op in tv_ops] == ["BANNER", "SUBJECTS_MOVIE"]
        assert [b["subjectId"] for b in tv_ops[0]["banner"]["items"]] == ["222"]
        assert [s["subjectId"] for s in tv_ops[1]["subjects"]] == ["444"]

        assert client.get("/home?kind=short").status_code == 400
    finally:
        api.MovieBoxEngine.reset_instance()
