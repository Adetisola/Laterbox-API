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
                                    "imdbRatingCount": 17_000,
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
            "sort": "ForYou",
            "genre": "Action",
            "country": "United States",
            "year": "2024",
            "classify": None,
        }
        assert captured_posts[-1][1] == {
            "channelId": 1,
            "sort": "ForYou",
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
        tv_posts = [payload for _, payload in captured_posts if payload["channelId"] == 2]
        assert {(payload["sort"], payload["page"]) for payload in tv_posts} == {
            ("ForYou", 1), ("ForYou", 2), ("ForYou", 3), ("ForYou", 4), ("Rating", 1), ("Rating", 2),
        }
        for payload in tv_posts:
            assert {k: v for k, v in payload.items() if k not in ("sort", "page")} == {
                "channelId": 2, "perPage": 24, "genre": "Drama", "country": "Korea", "classify": "Hindi dub",
            }
        assert r_tv.json()["items"][0]["rating_count"] == 17_000

        # Anime & Sci-Fi & Fantasy support across TV and Movies
        r_anime_movies = client.get("/movies?genre=anime")
        assert r_anime_movies.status_code == 200
        assert captured_posts[-1][1]["genre"] == "Anime"

        r_fantasy_tv = client.get("/tv-series?genre=Fantasy")
        assert r_fantasy_tv.status_code == 200
        assert r_fantasy_tv.json()["filters_applied"]["genre"] == "Sci-Fi & Fantasy"
        assert captured_posts[-1][1]["genre"] == "Sci-Fi & Fantasy"

        r_scifi_fantasy_movies = client.get("/movies?genre=Sci-Fi%20%26%20Fantasy")
        assert r_scifi_fantasy_movies.status_code == 200
        assert r_scifi_fantasy_movies.json()["filters_applied"]["genre"] == "Sci-Fi & Fantasy"
        assert captured_posts[-1][1]["genre"] == "Sci-Fi"
    finally:
        api.MovieBoxEngine.reset_instance()


def test_catalogue_rejects_unverified_or_free_text_filters(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        client = TestClient(api.app)

        assert client.get("/movies?genre=SpaceOpera").status_code == 400
        assert client.get("/movies?country=Atlantis").status_code == 400
        assert client.get("/movies?year=2020_2025").status_code == 400
        assert client.get("/movies?sort=RANDOM").status_code == 400
        assert client.get("/tv-series?classify=Pirated").status_code == 400
    finally:
        api.MovieBoxEngine.reset_instance()


def test_home_retains_short_tv_excludes_sports_and_promo_and_supports_kind_filter(monkeypatch):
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
                            {"subjectId": "778", "subjectType": 7, "title": "Short TV Show"},
                            {"subjectId": "998", "subjectType": 9, "title": "Live Sport Subject"},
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
        assert [op["type"] for op in ops] == ["BANNER", "SUBJECTS_MOVIE", "SUBJECTS_MOVIE", "APPOINTMENT_LIST"]
        assert ops[0]["section_kind"] == "banner"
        assert [b["subjectId"] for b in ops[0]["banner"]["items"]] == ["111", "222"]
        assert [s["subjectId"] for s in ops[1]["subjects"]] == ["777"]
        assert [s["subjectId"] for s in ops[2]["subjects"]] == ["333", "444", "778"]
        assert ops[2]["section_kind"] == "rail"
        assert ops[3]["section_kind"] == "upcoming"
        assert "Anime" in all_resp.json()["data"]["genres"]
        assert "Sci-Fi & Fantasy" in all_resp.json()["data"]["genres"]
        assert "Western" in all_resp.json()["data"]["genres"]

        tv_resp = client.get("/home?kind=tv")
        assert tv_resp.status_code == 200
        tv_ops = tv_resp.json()["data"]["operatingList"]
        assert [op["type"] for op in tv_ops] == ["BANNER", "SUBJECTS_MOVIE", "SUBJECTS_MOVIE"]
        assert [b["subjectId"] for b in tv_ops[0]["banner"]["items"]] == ["222"]
        assert [s["subjectId"] for s in tv_ops[1]["subjects"]] == ["777"]
        assert [s["subjectId"] for s in tv_ops[2]["subjects"]] == ["444", "778"]

        movie_resp = client.get("/home?kind=movie")
        assert movie_resp.status_code == 200
        movie_ops = movie_resp.json()["data"]["operatingList"]
        assert [op["type"] for op in movie_ops] == ["BANNER", "SUBJECTS_MOVIE", "APPOINTMENT_LIST"]
        assert [s["subjectId"] for s in movie_ops[1]["subjects"]] == ["333"]

        assert client.get("/home?kind=short").status_code == 400
    finally:
        api.MovieBoxEngine.reset_instance()


def test_search_suggest_returns_null_for_keyword_items_and_search_deduplicates(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        eng = api.MovieBoxEngine.get_instance()

        class _SearchSession:
            def post(self, url, headers=None, json=None, data=None, timeout=None):
                if "search-suggest" in url:
                    return _RecordingResponse(
                        status_code=200,
                        json_data={
                            "data": {
                                "items": [
                                    {"type": 0, "word": "Avengers: Doomsday", "subject": None},
                                    {"type": 1, "subject": {"subjectId": 42, "title": "The Avengers", "detailPath": "avengers"}},
                                ]
                            }
                        },
                    )
                return _RecordingResponse(status_code=200, json_data={})

        def fake_api_request(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            return {
                "data": {
                    "items": [
                        {"subjectId": 101, "title": "Solo Leveling", "subjectType": 2, "genre": "Anime"},
                        {"subjectId": 101, "title": "Solo Leveling", "subjectType": 2, "genre": "Anime"},
                        {"subjectId": 202, "title": "Short Anime", "subjectType": 7, "genre": "Anime"},
                        {"subjectId": None, "title": "Broken", "subjectType": 1},
                    ]
                }
            }

        monkeypatch.setattr(eng, "_create_session", lambda: _SearchSession())
        monkeypatch.setattr(eng, "api_request", fake_api_request)
        eng.reset_session()
        client = TestClient(api.app)

        sug_resp = client.get("/search/suggest?q=av")
        assert sug_resp.status_code == 200
        suggestions = sug_resp.json()["suggestions"]
        assert suggestions[0] == {"title": "Avengers: Doomsday", "slug": None, "subject_id": None}
        assert suggestions[1] == {"title": "The Avengers", "slug": "avengers", "subject_id": "42"}

        search_resp = client.get("/search?q=solo")
        assert search_resp.status_code == 200
        results = search_resp.json()["results"]
        assert [r["subject_id"] for r in results] == ["101", "202"]
        assert results[1]["type"] == "Series"
    finally:
        api.MovieBoxEngine.reset_instance()


def test_home_and_tv_series_failover_caching_and_compound_genre_fallback(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        eng = api.MovieBoxEngine.get_instance()

        home_gets = []
        filter_posts = []

        class _FailoverSession:
            def get(self, url, headers=None, timeout=None):
                home_gets.append(url)
                if url.startswith("https://h5-api.aoneroom.com"):
                    return _RecordingResponse(status_code=503, json_data={})
                return _RecordingResponse(
                    status_code=200,
                    json_data={
                        "data": {
                            "operatingList": [
                                {
                                    "type": "SUBJECTS_MOVIE",
                                    "title": "Trending Now",
                                    "subjects": [
                                        {"subjectId": 10, "title": "Dune", "subjectType": 1},
                                        {"subjectId": 20, "title": "Severance", "subjectType": 2},
                                    ],
                                }
                            ]
                        }
                    },
                )

            def post(self, url, headers=None, json=None, timeout=None):
                filter_posts.append((url, dict(json or {})))
                if url.startswith("https://h5-api.aoneroom.com"):
                    return _RecordingResponse(status_code=502, json_data={})
                genre = (json or {}).get("genre")
                # Primary compound TV genre returns empty, mapped fallback ("Action") returns a series item
                if genre == "Action & Adventure":
                    return _RecordingResponse(status_code=200, json_data={"data": {"items": []}})
                return _RecordingResponse(
                    status_code=200,
                    json_data={
                        "data": {
                            "items": [
                                {"subjectId": 99, "title": "One Piece", "subjectType": 2, "genre": "Action"}
                            ],
                            "pager": {"page": 1, "perPage": 24, "totalCount": 1},
                        }
                    },
                )

        monkeypatch.setattr(eng, "_create_session", lambda: _FailoverSession())
        eng.reset_session()
        client = TestClient(api.app)

        # /home fails over to mirror, caches payload, and serves filtered view without re-hitting upstream
        h1 = client.get("/home")
        assert h1.status_code == 200
        assert len(home_gets) == 2
        h2 = client.get("/home?kind=tv")
        assert h2.status_code == 200
        assert len(home_gets) == 2
        tv_subjects = h2.json()["data"]["operatingList"][0]["subjects"]
        assert [s["subjectId"] for s in tv_subjects] == [20]

        # /tv-series with compound genre fails over mirror and falls back to mapped genre when empty
        tv1 = client.get("/tv-series?genre=Action+%26+Adventure")
        assert tv1.status_code == 200
        assert [x["subject_id"] for x in tv1.json()["items"]] == ["99"]
        assert any(p[1].get("genre") == "Action" for p in filter_posts)

        # Cached catalogue response avoids upstream hits until reset_session() clears caches
        posts_before_cached = len(filter_posts)
        tv2 = client.get("/tv-series?genre=Action+%26+Adventure")
        assert tv2.status_code == 200
        assert len(filter_posts) == posts_before_cached

        eng.reset_session()
        h3 = client.get("/home")
        assert h3.status_code == 200
        assert len(home_gets) > 2
    finally:
        api.MovieBoxEngine.reset_instance()


def test_movies_catalogue_forwards_description_and_imdb_id(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        eng = api._get_engine()

        class _MetaSession:
            def get(self, url, headers=None, params=None, timeout=None):
                return _RecordingResponse(status_code=404, json_data={})

            def post(self, url, headers=None, json=None, timeout=None):
                return _RecordingResponse(
                    status_code=200,
                    json_data={
                        "data": {
                            "items": [
                                {
                                    "subjectId": 501,
                                    "title": "Chrono Signal",
                                    "subjectType": 1,
                                    "genre": "Sci-Fi",
                                    "description": "A physicist trapped in a time loop solves a cold case.",
                                    "imdbId": "tt7654321",
                                },
                                {
                                    "subjectId": 502,
                                    "title": "Bare Title",
                                    "subjectType": 1,
                                    "genre": "Drama",
                                },
                            ],
                            "pager": {"page": 1, "perPage": 24, "totalCount": 2},
                        }
                    },
                )

        monkeypatch.setattr(eng, "_create_session", lambda: _MetaSession())
        eng.reset_session()
        client = TestClient(api.app)

        res = client.get("/movies?sort=Popular")
        assert res.status_code == 200
        items = res.json()["items"]
        assert items[0]["description"] == "A physicist trapped in a time loop solves a cold case."
        assert items[0]["imdb_id"] == "tt7654321"
        assert "description" not in items[1]
        assert "imdb_id" not in items[1]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_home_preserves_banner_dimensions_and_serves_stale_cache_on_upstream_failure(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        eng = api._get_engine()
        fail_upstream = False

        class _BannerAndStaleSession:
            def get(self, url, headers=None, params=None, timeout=None):
                if fail_upstream:
                    return _RecordingResponse(status_code=429, headers={"Retry-After": "12"}, json_data={})
                return _RecordingResponse(
                    status_code=200,
                    json_data={
                        "code": 0,
                        "data": {
                            "operatingList": [
                                {
                                    "type": "BANNER",
                                    "banner": {
                                        "items": [
                                            {
                                                "id": "b_land",
                                                "title": "Landscape Banner",
                                                "subjectType": 1,
                                                "subjectId": "701",
                                                "image": {
                                                    "url": "https://cdn.example/b_land.jpg",
                                                    "width": 1920,
                                                    "height": 1080,
                                                    "blurHash": "BLAND",
                                                },
                                                "subject": {
                                                    "subjectId": "701",
                                                    "title": "Landscape Banner",
                                                    "subjectType": 1,
                                                    "stills": {
                                                        "url": "https://cdn.example/b_still.jpg",
                                                        "width": 1280,
                                                        "height": 720,
                                                    },
                                                    "cover": {
                                                        "url": "https://cdn.example/b_poster.jpg",
                                                        "width": 600,
                                                        "height": 900,
                                                    },
                                                },
                                            },
                                            {
                                                "id": "b_port",
                                                "title": "Portrait Banner",
                                                "subjectType": 2,
                                                "subjectId": "702",
                                                "image": {
                                                    "url": "https://cdn.example/b_port.jpg",
                                                    "width": 600,
                                                    "height": 900,
                                                },
                                            },
                                        ]
                                    },
                                },
                                {
                                    "type": "SUBJECTS_MOVIE",
                                    "title": "Trending",
                                    "subjects": [
                                        {
                                            "subjectId": "801",
                                            "title": "Rail Card",
                                            "subjectType": 1,
                                            "cover": {
                                                "url": "https://cdn.example/rail_cover.jpg",
                                                "width": 600,
                                                "height": 900,
                                            },
                                        }
                                    ],
                                },
                            ]
                        },
                    },
                )

        monkeypatch.setattr(eng, "_create_session", lambda: _BannerAndStaleSession())
        eng.reset_session()
        client = TestClient(api.app)

        first = client.get("/home")
        assert first.status_code == 200
        ops = first.json()["data"]["operatingList"]
        banner_items = ops[0]["banner"]["items"]
        assert banner_items[0]["image"]["width"] == 1920
        assert banner_items[0]["image"]["height"] == 1080
        assert banner_items[0]["subject"]["stills"]["width"] == 1280
        assert banner_items[0]["subject"]["stills"]["height"] == 720
        assert banner_items[0]["subject"]["cover"]["height"] == 900
        assert banner_items[1]["image"]["width"] == 600
        assert banner_items[1]["image"]["height"] == 900
        # Non-banner rail items remain compacted without width/height bloat
        assert ops[1]["subjects"][0]["cover"] == {"url": "https://cdn.example/rail_cover.jpg"}

        # Force cache expiration while upstream returns 429 -> serves stale hero carousel gracefully
        fail_upstream = True
        with eng._catalogue_cache_lock:
            assert eng._home_cache is not None
            eng._home_cache = (0.0, eng._home_cache[1])

        stale_resp = client.get("/home")
        assert stale_resp.status_code == 200
        assert len(stale_resp.json()["data"]["operatingList"][0]["banner"]["items"]) == 2
    finally:
        api.MovieBoxEngine.reset_instance()


def test_home_preserves_multi_group_banners_anime_fallbacks_and_rail_stills_dimensions(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        eng = api.MovieBoxEngine.get_instance()

        first_group_items = [
            {
                "id": f"b_{i}",
                "title": f"Banner {i}",
                # First banner intentionally lacks subjectType (missing -> allowed on /home)
                **({"subjectType": 4, "genre": "Anime"} if i == 2 else {"subjectType": 1} if i > 2 else {}),
                "stills": {"url": f"https://cdn.example/b_{i}_still.jpg", "width": 1920, "height": 1080},
            }
            for i in range(1, 7)
        ]
        second_group_items = [
            # Duplicate b_1 must be deduped
            {"id": "b_1", "title": "Banner 1 Dup", "subjectType": 1, "image": {"url": "https://cdn.example/dup.jpg", "width": 1920, "height": 1080}},
            *[
                {
                    "subjectId": f"b_{i}",
                    "title": f"Banner {i}",
                    "subjectType": 2 if i % 2 == 0 else 1,
                    "image": {"url": f"https://cdn.example/b_{i}.jpg", "width": 1600, "height": 900},
                }
                for i in range(7, 14)  # 7..13 -> with b_1..b_6 that's 13 candidates, cap at 10 total!
            ],
        ]
        raw_home = {
            "code": 0,
            "data": {
                "operatingList": [
                    {"type": "BANNER", "opId": "hero_top", "banner": {"items": first_group_items}},
                    {"type": "BANNER", "opId": "hero_more", "banner": {"items": second_group_items}},
                    {
                        "type": "SUBJECTS_MOVIE",
                        "title": "Anime & Landscape Stills",
                        "subjects": [
                            {
                                "id": "an_1",
                                "title": "Demon Slayer",
                                "subjectType": 4,
                                "type": "Anime Movie",
                                "genre": "Anime,Action",
                                "cover": {"url": "https://cdn.example/an1_cover.jpg", "width": 600, "height": 900},
                                "stills": {"url": "https://cdn.example/an1_still.jpg", "width": 1920, "height": 1080},
                            },
                            {
                                "subjectId": "unk_2",
                                "title": "Missing Subject Type",
                                "stills": {"url": "https://cdn.example/unk2_still.jpg", "width": 1280, "height": 720},
                            },
                        ],
                    },
                ]
            },
        }

        class _MultiBannerSession:
            def get(self, url, headers=None, timeout=None):
                return _RecordingResponse(status_code=200, json_data=raw_home)

        monkeypatch.setattr(eng, "_create_session", lambda: _MultiBannerSession())
        eng.reset_session()
        client = TestClient(api.app)

        resp = client.get("/home")
        assert resp.status_code == 200
        ops = resp.json()["data"]["operatingList"]
        banner_ops = [op for op in ops if op["section_kind"] == "banner"]
        all_banners = [item for op in banner_ops for item in op["banner"]["items"]]
        assert len(all_banners) == 10
        assert [b.get("subjectId") or b.get("id") for b in all_banners] == [f"b_{i}" for i in range(1, 11)]
        assert all_banners[0]["stills"]["width"] == 1920
        assert all_banners[0]["stills"]["height"] == 1080

        rail_subjects = [op for op in ops if op["section_kind"] == "rail"][0]["subjects"]
        assert [s["subjectId"] for s in rail_subjects] == ["an_1", "unk_2"]
        assert rail_subjects[0]["cover"] == {"url": "https://cdn.example/an1_cover.jpg"}
        assert rail_subjects[0]["stills"] == {"url": "https://cdn.example/an1_still.jpg", "width": 1920, "height": 1080}
        assert rail_subjects[1]["stills"] == {"url": "https://cdn.example/unk2_still.jpg", "width": 1280, "height": 720}
    finally:
        api.MovieBoxEngine.reset_instance()




