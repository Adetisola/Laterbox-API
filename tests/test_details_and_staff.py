from fastapi.testclient import TestClient

import api


class _MockResp:
    def __init__(self, status_code=200, json_data=None):
        self.status_code = status_code
        self._json = json_data if json_data is not None else {}

    def json(self):
        return self._json


def test_detail_enriches_stars_stills_seasons_all_ep_and_related(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        eng = api.MovieBoxEngine.get_instance()

        def fake_api_request(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            assert "/subject-api/get?subjectId=6207982430134357800" in path_or_url
            return {
                "data": {
                    "subjectId": 6207982430134357800,
                    "title": "Breaking Bad",
                    "subjectType": 2,
                    "description": "A chemistry teacher turns to cooking.",
                    "releaseDate": "2008-01-20",
                    "duration": 2700,
                    "imdbRatingValue": "9.5",
                    "imdbId": "tt0903747",
                    "genre": "Crime,Drama",
                    "countryName": "United States",
                    "language": "English",
                    "cover": {"url": "https://cdn.example/poster.jpg", "width": 400, "height": 600, "blurHash": "L01"},
                    "detailUrl": "https://moviebox.ph/detail/breaking-bad",
                    "dubs": [{"subjectId": 99, "lanName": "Spanish", "language": "es"}],
                }
            }

        class _H5Session:
            def get(self, url, headers=None, timeout=None):
                if "/detail?" in url:
                    return _MockResp(
                        200,
                        {
                            "data": {
                                "subject": {
                                    "stills": {
                                        "url": "https://cdn.example/still.jpg",
                                        "width": 1375,
                                        "height": 773,
                                        "blurHash": "L99",
                                    }
                                },
                                "stars": [
                                    {
                                        "staffId": "101",
                                        "staffType": 1,
                                        "name": "Bryan Cranston",
                                        "character": "Walter White",
                                        "avatarUrl": "https://cdn.example/bryan.jpg",
                                        "detailPath": "bryan-cranston",
                                    },
                                    {
                                        "staffId": "102",
                                        "staffType": 2,
                                        "name": "Vince Gilligan",
                                        "character": "",
                                        "avatarUrl": "",
                                    },
                                ],
                                "resource": {
                                    "seasons": [
                                        {
                                            "se": 1,
                                            "maxEp": 7,
                                            "allEp": "1,2,4,5,6,7",
                                            "resolutions": [{"resolution": 1080}],
                                        }
                                    ]
                                },
                            }
                        },
                    )
                if "/subject/detail-rec" in url:
                    return _MockResp(
                        200,
                        {
                            "data": {
                                "items": [
                                    {
                                        "subjectId": 555,
                                        "subjectType": 2,
                                        "title": "Better Call Saul",
                                        "cover": {"url": "https://cdn.example/bcs.jpg", "width": 300, "height": 450},
                                        "stills": {"url": "https://cdn.example/bcs_still.jpg", "width": 1280, "height": 720},
                                        "imdbRatingValue": "9.0",
                                        "releaseDate": "2015-02-08",
                                        "genre": "Crime,Drama",
                                        "detailPath": "better-call-saul",
                                    },
                                    {
                                        "subjectId": 888,
                                        "subjectType": 9,
                                        "title": "Filtered Sport",
                                    },
                                ]
                            }
                        },
                    )
                return _MockResp(404)

        monkeypatch.setattr(eng, "api_request", fake_api_request)
        monkeypatch.setattr(eng, "_create_session", lambda: _H5Session())
        eng.reset_session()
        client = TestClient(api.app)

        resp = client.get("/detail/6207982430134357800")
        assert resp.status_code == 200
        body = resp.json()
        assert body["subject_id"] == "6207982430134357800"
        assert body["imdb_id"] == "tt0903747"
        assert body["cover"] == "https://cdn.example/poster.jpg"
        assert body["cover_width"] == 400
        assert body["cover_height"] == 600
        assert body["stills"] == {
            "url": "https://cdn.example/still.jpg",
            "width": 1375,
            "height": 773,
            "blur_hash": "L99",
        }
        assert len(body["stars"]) == 2
        assert body["stars"][0] == {
            "staff_id": "101",
            "staff_type": 1,
            "name": "Bryan Cranston",
            "character": "Walter White",
            "avatar_url": "https://cdn.example/bryan.jpg",
            "detail_path": "bryan-cranston",
        }
        assert body["seasons"][0]["all_ep"] == [1, 2, 4, 5, 6, 7]
        assert len(body["related"]) == 1
        assert body["related"][0]["subject_id"] == "555"
        assert body["related"][0]["stills"]["url"] == "https://cdn.example/bcs_still.jpg"
    finally:
        api.MovieBoxEngine.reset_instance()


def test_episodes_merges_h5_all_ep_and_falls_back_when_native_403(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        eng = api.MovieBoxEngine.get_instance()

        def failing_api_request(*args, **kwargs):
            raise api.HTTPException(status_code=502, detail="API returned HTTP 403")

        class _H5Session:
            def get(self, url, headers=None, timeout=None):
                return _MockResp(
                    200,
                    {
                        "data": {
                            "resource": {
                                "seasons": [
                                    {"se": 1, "maxEp": 7, "allEp": "1,2,4,5,6,7", "resolutions": []},
                                ]
                            }
                        }
                    },
                )

        monkeypatch.setattr(eng, "api_request", failing_api_request)
        monkeypatch.setattr(eng, "_create_session", lambda: _H5Session())
        eng.reset_session()
        client = TestClient(api.app)

        resp = client.get("/episodes/6207982430134357800")
        assert resp.status_code == 200
        seasons = resp.json()["seasons"]
        assert len(seasons) == 1
        assert seasons[0]["season"] == 1
        assert seasons[0]["episode_count"] == 7
        assert seasons[0]["all_ep"] == [1, 2, 4, 5, 6, 7]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_staff_titles_validates_id_and_filters_subject_types(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        eng = api.MovieBoxEngine.get_instance()

        class _StaffSession:
            def get(self, url, headers=None, timeout=None):
                assert "staffId=101" in url
                return _MockResp(
                    200,
                    {
                        "data": {
                            "pager": {"totalCount": 3},
                            "items": [
                                {
                                    "subjectId": 6207982430134357800,
                                    "subjectType": 2,
                                    "title": "Breaking Bad",
                                    "cover": {"url": "https://cdn.example/bb.jpg", "width": 400, "height": 600},
                                    "releaseDate": "2008-01-20",
                                    "imdbRatingValue": "9.5",
                                    "genre": "Crime,Drama",
                                },
                                {
                                    "subjectId": 777,
                                    "subjectType": 7,
                                    "title": "Short Drama",
                                },
                                {
                                    "subjectId": 999,
                                    "subjectType": 9,
                                    "title": "Live Sport Event",
                                },
                            ],
                        }
                    },
                )

        monkeypatch.setattr(eng, "_create_session", lambda: _StaffSession())
        eng.reset_session()
        client = TestClient(api.app)

        assert client.get("/staff/not-numeric/titles").status_code == 400

        resp = client.get("/staff/101/titles?page=1&per_page=20")
        assert resp.status_code == 200
        body = resp.json()
        assert body["staff_id"] == "101"
        assert [item["subject_id"] for item in body["items"]] == ["6207982430134357800", "777"]
        assert body["items"][0]["title"] == "Breaking Bad"
        assert body["items"][1]["type"] == "Series"
    finally:
        api.MovieBoxEngine.reset_instance()


def test_detail_falls_back_to_h5_when_native_fails(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        eng = api.MovieBoxEngine.get_instance()

        def failing_api_request(*args, **kwargs):
            raise api.HTTPException(status_code=502, detail="API returned HTTP 403")

        class _H5Session:
            def get(self, url, headers=None, timeout=None):
                if "/detail?" in url:
                    return _MockResp(
                        200,
                        {
                            "data": {
                                "subject": {
                                    "subjectId": 8906247916759695608,
                                    "subjectType": 1,
                                    "title": "Avatar",
                                    "description": "Pandora.",
                                    "releaseDate": "2009-12-18",
                                    "duration": 9720,
                                    "imdbRatingValue": "7.9",
                                    "genre": "Action,Sci-Fi",
                                    "countryName": "United States",
                                    "cover": {"url": "https://cdn.example/avatar.jpg", "width": 400, "height": 600},
                                    "stills": {"url": "https://cdn.example/avatar_still.jpg", "width": 1024, "height": 428},
                                    "detailPath": "avatar",
                                },
                                "stars": [],
                            }
                        },
                    )
                return _MockResp(200, {"data": {"items": []}})

        monkeypatch.setattr(eng, "api_request", failing_api_request)
        monkeypatch.setattr(eng, "_create_session", lambda: _H5Session())
        eng.reset_session()
        client = TestClient(api.app)

        resp = client.get("/detail/8906247916759695608")
        assert resp.status_code == 200
        body = resp.json()
        assert body["title"] == "Avatar"
        assert body["type"] == "Movie"
        assert body["cover"] == "https://cdn.example/avatar.jpg"
        assert body["stills"]["url"] == "https://cdn.example/avatar_still.jpg"
    finally:
        api.MovieBoxEngine.reset_instance()


def test_episode_sizes_resolves_progressive_qualities_and_caches_streams(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        eng = api.MovieBoxEngine.get_instance()
        eng.bearer_token = "warm-token"

        upstream_play_calls = []

        def fake_api_request(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            if "season-info" in path_or_url:
                return {
                    "data": {
                        "seasons": [
                            {"se": 1, "maxEp": 2, "allEp": "1,2", "resolutions": [{"resolution": 1080}, {"resolution": 720}]}
                        ]
                    }
                }
            if "play-info" in path_or_url:
                upstream_play_calls.append(path_or_url)
                ep = 1 if "ep=1" in path_or_url else 2
                mb_1080 = 420 * 1024 * 1024 if ep == 1 else 390 * 1024 * 1024
                mb_720 = 210 * 1024 * 1024 if ep == 1 else 195 * 1024 * 1024
                return {
                    "data": {
                        "streams": [
                            {
                                "url": f"https://cdn.example/s1e{ep}_1080.mp4",
                                "format": "MP4",
                                "resolution": 1080,
                                "size": mb_1080,
                                "codecName": "h264",
                                "duration": 2700,
                            },
                            {
                                "url": f"https://cdn.example/s1e{ep}_720.mp4",
                                "format": "MP4",
                                "resolutions": "720p",
                                "size": mb_720,
                                "codecName": "h264",
                                "duration": 2700,
                            },
                            {
                                "url": f"https://cdn.example/s1e{ep}.mpd",
                                "format": "DASH",
                                "resolutions": "1080",
                                "size": 0,
                            },
                        ]
                    }
                }
            return {"data": {}}

        class _NoWebSession:
            def get(self, url, headers=None, timeout=None):
                return _MockResp(404)

        monkeypatch.setattr(eng, "api_request", fake_api_request)
        monkeypatch.setattr(eng, "_create_session", lambda: _NoWebSession())
        eng.reset_session()
        client = TestClient(api.app)

        resp = client.get("/episodes/6207982430134357800/sizes?se=1&detail_path=breaking-bad")
        assert resp.status_code == 200
        body = resp.json()
        assert body["subject_id"] == "6207982430134357800"
        assert body["season"] == 1
        assert body["available_qualities"] == [1080, 720]
        assert len(body["episodes"]) == 2
        assert body["episodes"][0]["episode"] == 1
        assert body["episodes"][0]["sizes_mb"] == {"1080": 420.0, "720": 210.0}
        assert body["episodes"][1]["episode"] == 2
        assert body["episodes"][1]["sizes_mb"] == {"1080": 390.0, "720": 195.0}
        assert len(upstream_play_calls) == 2

        # Second call for episode 1 via /api/stream or /episodes/.../sizes hits TTL cache without new upstream play calls
        resp_cached = client.get("/api/stream/6207982430134357800?se=1&ep=1&detail_path=breaking-bad")
        assert resp_cached.status_code == 200
        assert resp_cached.json()["count"] == 3
        assert len(upstream_play_calls) == 2
    finally:
        api.MovieBoxEngine.reset_instance()


def test_detail_extracts_normalized_trailer_and_rejects_mismatched_subject(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        eng = api.MovieBoxEngine.get_instance()

        def fake_api_request(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            if "subjectId=101" in path_or_url:
                return {
                    "data": {
                        "subjectId": 101,
                        "title": "Dune: Part Two",
                        "subjectType": 1,
                        "trailer": {
                            "subjectId": 101,
                            "duration": 145,
                            "cover": {"url": "https://cdn.example/dune_trailer.jpg"},
                            "videoAddress": {
                                "url": "https://cdn.example/dune_trailer.mp4",
                                "duration": 145,
                                "width": 1280,
                                "height": 720,
                            },
                        },
                    }
                }
            return {
                "data": {
                    "subjectId": 202,
                    "title": "Other Movie",
                    "subjectType": 1,
                    "trailer": {
                        "subjectId": 999,
                        "videoAddress": {"url": "https://cdn.example/wrong_trailer.mp4"},
                    },
                }
            }

        class _H5Session:
            def get(self, url, headers=None, timeout=None):
                return _MockResp(200, {"data": {"subject": {}, "items": []}})

        monkeypatch.setattr(eng, "api_request", fake_api_request)
        monkeypatch.setattr(eng, "_create_session", lambda: _H5Session())
        eng.reset_session()
        client = TestClient(api.app)

        ok_resp = client.get("/detail/101")
        assert ok_resp.status_code == 200
        ok_body = ok_resp.json()
        assert ok_body["trailer_url"] == "https://cdn.example/dune_trailer.mp4"
        assert ok_body["trailer"]["url"] == "https://cdn.example/dune_trailer.mp4"
        assert ok_body["trailer"]["videoAddress"]["url"] == "https://cdn.example/dune_trailer.mp4"
        assert ok_body["trailer"]["duration_sec"] == 145
        assert ok_body["trailer"]["headers"]["Referer"] == "https://moviebox.ph/"

        mismatch_resp = client.get("/detail/202")
        assert mismatch_resp.status_code == 200
        mismatch_body = mismatch_resp.json()
        assert mismatch_body["trailer"] is None
        assert mismatch_body["trailer_url"] is None
        assert mismatch_body["intro_start_ms"] is None
        assert mismatch_body["intro_end_ms"] is None
        assert mismatch_body["recap_start_ms"] is None
        assert mismatch_body["recap_end_ms"] is None
    finally:
        api.MovieBoxEngine.reset_instance()


def test_stream_passes_through_optional_intro_recap_markers_and_returns_none_when_absent(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        eng = api.MovieBoxEngine.get_instance()

        def fake_api_request(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            if "subjectId=101" in path_or_url:
                return {
                    "data": {
                        "introStart": 15,
                        "introEnd": 85,
                        "recap": {"start_ms": 0, "end_ms": 12000},
                        "streams": [
                            {"id": "1", "url": "https://cdn.example/with_markers.mp4", "format": "MP4", "resolution": 720, "size": 104857600}
                        ],
                    }
                }
            return {
                "data": {
                    "streams": [
                        {"id": "2", "url": "https://cdn.example/no_markers.mp4", "format": "MP4", "resolution": 720, "size": 104857600}
                    ]
                }
            }

        class _NoWebSession:
            def get(self, url, headers=None, timeout=None):
                return _MockResp(404)

        monkeypatch.setattr(eng, "api_request", fake_api_request)
        monkeypatch.setattr(eng, "_create_session", lambda: _NoWebSession())
        eng.reset_session()
        eng.bearer_token = "tok"
        client = TestClient(api.app)

        with_markers = client.get("/api/stream/101?se=1&ep=2&detail_path=sample")
        assert with_markers.status_code == 200
        body = with_markers.json()
        assert body["intro_start_ms"] == 15_000
        assert body["intro_end_ms"] == 85_000
        assert body["recap_start_ms"] == 0
        assert body["recap_end_ms"] == 12_000

        without_markers = client.get("/api/stream/202?se=1&ep=1&detail_path=sample")
        assert without_markers.status_code == 200
        body2 = without_markers.json()
        assert body2["intro_start_ms"] is None
        assert body2["intro_end_ms"] is None
        assert body2["recap_start_ms"] is None
        assert body2["recap_end_ms"] is None
    finally:
        api.MovieBoxEngine.reset_instance()


def test_detail_preserves_h5_trailer_when_native_trailer_empty_or_mismatched_and_emits_duration_sec(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        eng = api.MovieBoxEngine.get_instance()

        def fake_api_request(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            # Native endpoint returns formatted string duration and an invalid/mismatched truthy trailer dict
            if "subjectId=501" in path_or_url:
                return {
                    "data": {
                        "subjectId": 501,
                        "title": "Avatar Test",
                        "duration": "2h 42m",
                        "trailer": {
                            "subjectId": 999999,
                            "videoAddress": {"url": "https://cdn.example/wrong_subject.mp4"},
                        },
                    }
                }
            return {
                "data": {
                    "subjectId": 502,
                    "title": "Empty Native Trailer",
                    "duration": "1h 35m",
                    "trailer": {"videoAddress": {"url": ""}},
                }
            }

        class _H5Session:
            def get(self, url, headers=None, timeout=None):
                if "/detail?" in url and "501" in url:
                    return _MockResp(
                        200,
                        {
                            "data": {
                                "subject": {
                                    "subjectId": "501",
                                    "title": "Avatar Test",
                                    "duration": 9720,
                                    "trailer": {
                                        "cover": {"url": "https://cdn.example/avatar_t.jpg"},
                                        "videoAddress": {
                                            "url": "https://macdn.aoneroom.com/media/avatar-sd.mp4",
                                            "duration": 148,
                                        },
                                    },
                                }
                            }
                        },
                    )
                if "/detail?" in url and "502" in url:
                    return _MockResp(
                        200,
                        {
                            "data": {
                                "subject": {"subjectId": "502", "title": "Empty Native Trailer", "duration": 5700},
                                "trailer": {
                                    "videoAddress": {"url": "https://macdn.aoneroom.com/media/h5data-sd.mp4", "duration": 92}
                                },
                            }
                        },
                    )
                if "/subject/detail-rec" in url:
                    # First domain fails with 502, failover domain succeeds
                    if "h5-api.aoneroom.com" in url:
                        return _MockResp(502)
                    return _MockResp(200, {"data": {"items": [{"subjectId": 777, "title": "Related Hit", "subjectType": 1}]}})
                return _MockResp(404)

        monkeypatch.setattr(eng, "api_request", fake_api_request)
        monkeypatch.setattr(eng, "_create_session", lambda: _H5Session())
        eng.reset_session()
        client = TestClient(api.app)

        res1 = client.get("/detail/501")
        assert res1.status_code == 200
        b1 = res1.json()
        assert b1["trailer_url"] == "https://macdn.aoneroom.com/media/avatar-sd.mp4"
        assert b1["trailer"]["url"] == "https://macdn.aoneroom.com/media/avatar-sd.mp4"
        assert b1["trailer"]["duration_sec"] == 148
        assert b1["duration"] == "2h 42m"
        assert b1["duration_sec"] == 9720
        assert len(b1["related"]) == 1 and b1["related"][0]["subject_id"] == "777"

        res2 = client.get("/detail/502")
        assert res2.status_code == 200
        b2 = res2.json()
        assert b2["trailer_url"] == "https://macdn.aoneroom.com/media/h5data-sd.mp4"
        assert b2["duration_sec"] == 5700
    finally:
        api.MovieBoxEngine.reset_instance()


def test_get_streams_filters_stub_clips_adds_hls_and_safe_hakunaymatata_headers(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        eng = api.MovieBoxEngine.get_instance()
        eng.bearer_token = "warm-tok"

        class _PlaySession:
            def get(self, url, headers=None, timeout=None):
                if "/subject/play" in url:
                    if url.startswith("https://h5-api.aoneroom.com"):
                        return _MockResp(503)
                    return _MockResp(
                        200,
                        {
                            "data": {
                                "streams": [
                                    {
                                        "url": "https://valiw.hakunaymatata.com/real/movie_720.mp4",
                                        "format": "MP4",
                                        "resolution": 720,
                                        "size": 450_000_000,
                                        "duration": 5400,
                                        "signHeaderKey": "X-MB-Token",
                                        "signCookie": "Edge-Cache-Cookie=abc123",
                                    }
                                ],
                                "hls": [
                                    {
                                        "url": "https://cdn.example/master.m3u8",
                                        "resolution": 1080,
                                        "codecName": "h264",
                                        "signHeaderKey": "X-MB-Token",
                                        "signCookie": "Edge-Cache-Cookie=hls456",
                                    }
                                ],
                            }
                        },
                    )
                return _MockResp(404)

        def fake_api_request(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            return {
                "data": {
                    "streams": [
                        {
                            "url": "https://macdn.aoneroom.com/other/2026/10/10/80da52722ee7de7a4303290af6783424.mp4",
                            "format": "MP4",
                            "resolution": 1080,
                            "size": 820_000,
                            "duration": 23,
                        },
                        {
                            "url": "https://macdn.aoneroom.com/other/2026/11/01/short_promo_stub.mp4",
                            "format": "MP4",
                            "resolution": 720,
                            "size": 1_500_000,
                            "duration": 20,
                        },
                        {
                            "url": "https://macdn.aoneroom.com/other/2026/11/01/full_movie_real.mp4",
                            "format": "MP4",
                            "resolution": 480,
                            "size": 320_000_000,
                            "duration": 5400,
                        },
                    ]
                }
            }

        monkeypatch.setattr(eng, "api_request", fake_api_request)
        monkeypatch.setattr(eng, "_create_session", lambda: _PlaySession())
        eng.reset_session()
        client = TestClient(api.app)

        resp = client.get("/api/stream/9901?detail_path=avatar-sample")
        assert resp.status_code == 200
        streams = resp.json()["streams"]
        urls = [s["url"] for s in streams]
        assert not any("80da52722ee7de7a4303290af6783424" in u for u in urls)
        assert not any("short_promo_stub.mp4" in u for u in urls)
        # Valid web candidates exist, so native v4 probing is skipped.
        assert "https://valiw.hakunaymatata.com/real/movie_720.mp4" in urls
        mp4_stream = next(s for s in streams if s["url"].endswith("movie_720.mp4"))
        assert mp4_stream["headers"]["Referer"] == "https://moviebox.ph/"
        assert mp4_stream["headers"]["Origin"] == "https://moviebox.ph"
        assert mp4_stream["headers"]["X-MB-Token"] == "Edge-Cache-Cookie=abc123"
        assert mp4_stream["headers"]["Cookie"] == "Edge-Cache-Cookie=abc123"

        hls_stream = next(s for s in streams if s["format"] == "HLS")
        assert hls_stream["url"] == "https://cdn.example/master.m3u8"
        assert hls_stream["headers"]["X-MB-Token"] == "Edge-Cache-Cookie=hls456"
    finally:
        api.MovieBoxEngine.reset_instance()




