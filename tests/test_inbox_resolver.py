"""Unit tests for /api/inbox/* resolution endpoints (Twitter, Instagram, Spotify) and SSRF-safe Instagram proxy."""

from __future__ import annotations

import json
from typing import Any, Dict

import httpx

import api
import inbox_resolver
import security
from tests.test_support import make_test_client


def _bypass_auth(monkeypatch) -> None:
    monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
    monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)


def test_twitter_syndication_token_and_multi_video_variants(monkeypatch) -> None:
    _bypass_auth(monkeypatch)

    assert inbox_resolver.compute_twitter_syndication_token("20") == "6dq1a2"

    seen_urls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        return httpx.Response(
            200,
            json={
                "video": {
                    "durationMs": 11093,
                    "poster": "https://pbs.twimg.com/thumb.jpg",
                    "variants": [
                        {"type": "application/x-mpegURL", "src": "https://video.twimg.com/p.m3u8"},
                        {"type": "video/mp4", "src": "https://video.twimg.com/ext_tw_video/1/pu/vid/480x270/a.mp4"},
                    ],
                },
                "mediaDetails": [
                    {
                        "type": "video",
                        "media_url_https": "https://pbs.twimg.com/thumb.jpg",
                        "video_info": {
                            "duration_millis": 11093,
                            "variants": [
                                {"bitrate": 256000, "content_type": "video/mp4", "url": "https://video.twimg.com/ext_tw_video/1/pu/vid/480x270/a.mp4"},
                                {"bitrate": 2176000, "content_type": "video/mp4", "url": "https://video.twimg.com/ext_tw_video/1/pu/vid/1280x720/b.mp4"},
                            ],
                        },
                    },
                    {
                        "type": "video",
                        "video_info": {
                            "duration_millis": 8000,
                            "variants": [
                                {"bitrate": 3200000, "content_type": "video/mp4", "url": "https://video.twimg.com/ext_tw_video/2/pu/vid/1920x1080/c.mp4"},
                            ],
                        },
                    },
                ],
            },
            request=req,
        )

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(inbox_resolver, "_get_httpx", lambda: type("M", (), {
        "Client": lambda *a, **kw: orig_client(transport=transport),
        "TimeoutException": httpx.TimeoutException,
    })())

    client = make_test_client(api.app)
    resp = client.post("/api/inbox/resolve/twitter", json={"url": "https://x.com/TwitterDev/status/1460323737035677698"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["type"] == "video"
    assert body["thumbnail"] == "https://pbs.twimg.com/thumb.jpg"
    assert body["duration_ms"] == 11093
    assert [v["quality"] for v in body["variants"]] == ["1080p", "720p", "270p"]
    assert body["variants"][0]["bitrate"] == 3200000
    assert seen_urls == ["https://cdn.syndication.twimg.com/tweet-result?id=1460323737035677698"]


def test_twitter_retries_with_token_on_4xx_and_returns_404_if_both_fail(monkeypatch) -> None:
    _bypass_auth(monkeypatch)

    seen_urls: list[str] = []

    def retry_handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        if "token=" not in str(req.url):
            return httpx.Response(403, json={"error": "forbidden"}, request=req)
        return httpx.Response(
            200,
            json={
                "video": {
                    "durationMs": 5000,
                    "variants": [
                        {"type": "video/mp4", "src": "https://video.twimg.com/ext_tw_video/1/pu/vid/1280x720/b.mp4", "bitrate": 2176000},
                    ],
                }
            },
            request=req,
        )

    transport = httpx.MockTransport(retry_handler)
    orig_client = httpx.Client
    monkeypatch.setattr(inbox_resolver, "_get_httpx", lambda: type("M", (), {
        "Client": lambda *a, **kw: orig_client(transport=transport),
        "TimeoutException": httpx.TimeoutException,
    })())

    client = make_test_client(api.app)
    resp = client.post("/api/inbox/resolve/twitter", json={"url": "https://x.com/NASA/status/1460323737035677698"})
    assert resp.status_code == 200
    assert len(seen_urls) == 2
    assert "token=" not in seen_urls[0]
    assert "token=" in seen_urls[1]

    both_fail_urls: list[str] = []

    def fail_handler(req: httpx.Request) -> httpx.Response:
        both_fail_urls.append(str(req.url))
        return httpx.Response(403 if "token=" not in str(req.url) else 404, json={}, request=req)

    transport_fail = httpx.MockTransport(fail_handler)
    monkeypatch.setattr(inbox_resolver, "_get_httpx", lambda: type("M", (), {
        "Client": lambda *a, **kw: orig_client(transport=transport_fail),
        "TimeoutException": httpx.TimeoutException,
    })())
    resp_fail = client.post("/api/inbox/resolve/twitter", json={"url": "https://x.com/NASA/status/1460323737035677698"})
    assert resp_fail.status_code == 404
    assert resp_fail.json()["detail"] == "no_media"
    assert len(both_fail_urls) == 2


def test_twitter_returns_404_no_media_for_photo_or_text_only(monkeypatch) -> None:
    _bypass_auth(monkeypatch)

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": "photo only", "mediaDetails": [{"type": "photo", "media_url_https": "https://pbs.twimg.com/p.jpg"}]}, request=req)

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(inbox_resolver, "_get_httpx", lambda: type("M", (), {
        "Client": lambda *a, **kw: orig_client(transport=transport),
        "TimeoutException": httpx.TimeoutException,
    })())

    client = make_test_client(api.app)
    resp = client.post("/api/inbox/resolve/twitter", json={"url": "https://twitter.com/SpaceX/status/736313781907685376"})
    assert resp.status_code == 404
    assert resp.json()["detail"] == "no_media"


def test_instagram_parses_video_carousel_and_photo(monkeypatch) -> None:
    _bypass_auth(monkeypatch)

    escaped_reel_context = json.dumps({
        "gql_data": {
            "shortcode_media": {
                "is_video": True,
                "video_url": "https://scontent-sin6-1.cdninstagram.com/v/reel.mp4",
                "display_url": "https://scontent-sin6-1.cdninstagram.com/v/thumb.jpg",
            }
        }
    })
    escaped_blocked_reel = json.dumps({
        "context": {"copyright_blocked": True},
        "gql_data": {
            "shortcode_media": {
                "is_video": True,
                "display_url": "https://scontent-sin6-1.cdninstagram.com/v/cover.jpg",
            }
        },
    })
    responses: Dict[str, str] = {
        "REEL1": f'<script>"contextJSON":{json.dumps(escaped_reel_context)}</script>',
        "CARO1": '<script>{"shortcode_media":{"edge_sidecar_to_children":{"edges":[{"node":{"is_video":false,"display_url":"https://scontent.cdninstagram.com/img1.jpg"}},{"node":{"is_video":true,"video_url":"https://scontent.cdninstagram.com/vid2.mp4","display_url":"https://scontent.cdninstagram.com/th2.jpg"}}]}}}</script>',
        "PHOT1": '<a class="EmbeddedMedia"><img class="EmbeddedMediaImage" alt="pic" src="https://scontent.cdninstagram.com/solo.jpg&amp;ccb=7-5"></a>',
        "BLKD1": f'<script>"contextJSON":{json.dumps(escaped_blocked_reel)}</script><img class="EmbeddedMediaImage" src="https://scontent-sin6-1.cdninstagram.com/v/cover.jpg">',
    }

    def handler(req: httpx.Request) -> httpx.Response:
        for code, html_body in responses.items():
            if f"/p/{code}/embed/captioned/" in str(req.url):
                assert req.headers.get("user-agent") == "Mozilla/5.0"
                assert req.headers.get("referer") == "https://www.instagram.com/"
                return httpx.Response(200, text=html_body, request=req)
        return httpx.Response(404, text="", request=req)

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client
    monkeypatch.setattr(inbox_resolver, "_get_httpx", lambda: type("M", (), {
        "Client": lambda *a, **kw: orig_client(transport=transport),
        "TimeoutException": httpx.TimeoutException,
    })())

    client = make_test_client(api.app)
    r_vid = client.post("/api/inbox/resolve/instagram", json={"url": "https://www.instagram.com/reel/REEL1/"})
    assert r_vid.status_code == 200
    assert r_vid.json() == {
        "type": "video",
        "url": "https://scontent-sin6-1.cdninstagram.com/v/reel.mp4",
        "thumbnail": "https://scontent-sin6-1.cdninstagram.com/v/thumb.jpg",
        "requires_referer": True,
        "download_headers": {"Referer": "https://www.instagram.com/"},
    }

    r_car = client.post("/api/inbox/resolve/instagram", json={"url": "https://www.instagram.com/p/CARO1/"})
    assert r_car.status_code == 200
    assert r_car.json()["type"] == "carousel"
    assert r_car.json()["requires_referer"] is True
    assert r_car.json()["download_headers"] == {"Referer": "https://www.instagram.com/"}
    assert len(r_car.json()["items"]) == 2
    assert r_car.json()["items"][1]["type"] == "video"

    r_img = client.post("/api/inbox/resolve/instagram", json={"url": "https://www.instagram.com/p/PHOT1/"})
    assert r_img.status_code == 200
    assert r_img.json() == {
        "type": "image",
        "url": "https://scontent.cdninstagram.com/solo.jpg&ccb=7-5",
        "requires_referer": True,
        "download_headers": {"Referer": "https://www.instagram.com/"},
    }

    r_blk = client.post("/api/inbox/resolve/instagram", json={"url": "https://www.instagram.com/reel/BLKD1/"})
    assert r_blk.status_code == 404
    assert r_blk.json()["detail"] == "no_media"


def test_instagram_download_endpoint_redirects_without_proxying_bytes(monkeypatch) -> None:
    _bypass_auth(monkeypatch)

    client = make_test_client(api.app)
    bad_host = client.get("/api/inbox/download/instagram", params={"url": "https://evil.example.com/payload.mp4"}, follow_redirects=False)
    assert bad_host.status_code == 400

    ssrf_metadata = client.get("/api/inbox/download/instagram", params={"url": "http://169.254.169.254/"}, follow_redirects=False)
    assert ssrf_metadata.status_code == 400

    ssrf_https_metadata = client.get("/api/inbox/download/instagram", params={"url": "https://169.254.169.254/latest/meta-data/"}, follow_redirects=False)
    assert ssrf_https_metadata.status_code == 400

    non_cdn_ig = client.get("/api/inbox/download/instagram", params={"url": "https://www.instagram.com/p/ABC123/"}, follow_redirects=False)
    assert non_cdn_ig.status_code == 400

    bad_scheme = client.get("/api/inbox/download/instagram", params={"url": "http://scontent.cdninstagram.com/v.mp4"}, follow_redirects=False)
    assert bad_scheme.status_code == 400

    def fail_if_called():
        raise AssertionError("Backend must not fetch or proxy Instagram CDN bytes")

    monkeypatch.setattr(inbox_resolver, "_get_httpx", fail_if_called)

    ig_url = "https://scontent-sin6-1.cdninstagram.com/v/clip.mp4"
    ok = client.get("/api/inbox/download/instagram", params={"url": ig_url}, follow_redirects=False)
    assert ok.status_code == 307
    assert ok.headers["location"] == ig_url
    assert ok.headers["cache-control"] == "no-store"

    fb_url = "https://video-sin6-1.xx.fbcdn.net/v/clip.mp4"
    ok_fb = client.get("/api/inbox/download/instagram", params={"url": fb_url}, follow_redirects=False)
    assert ok_fb.status_code == 307
    assert ok_fb.headers["location"] == fb_url


def test_spotify_resolves_via_spotify_metadata_and_piped_youtube_match(monkeypatch) -> None:
    _bypass_auth(monkeypatch)
    inbox_resolver._reset_spotify_token_cache()
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "sp_test_id")
    monkeypatch.setenv("SPOTIFY_CLIENT_SECRET", "sp_test_secret")
    monkeypatch.setenv("PIPED_API_BASE_URL", "https://piped.video/api/v1")
    client = make_test_client(api.app)

    orig_client = httpx.Client
    seen_verify: list[object] = []

    def ok_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url == "https://accounts.spotify.com/api/token":
            return httpx.Response(200, json={"access_token": "sp_tok_123", "expires_in": 3600}, request=req)
        if url == "https://api.spotify.com/v1/tracks/4cOdK2wGLETKBW3PvgPWqT":
            assert req.headers.get("authorization") == "Bearer sp_tok_123"
            return httpx.Response(
                200,
                json={
                    "name": "Never Gonna Give You Up",
                    "duration_ms": 213000,
                    "artists": [{"name": "Rick Astley"}],
                    "album": {
                        "name": "Whenever You Need Somebody",
                        "images": [{"url": "https://i.scdn.co/image/cover640.jpg", "width": 640}],
                    },
                },
                request=req,
            )
        if url.startswith("https://piped.video/api/v1/search?"):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "title": "Cover Song",
                            "duration": 213,
                            "url": "/watch?v=AAAAAAAAAAA",
                            "uploaderName": "RandomCovers",
                            "views": 999999999,
                        },
                        {
                            "title": "Rick Astley - Never Gonna Give You Up",
                            "duration": 214,
                            "url": "/watch?v=dQw4w9WgXcQ",
                            "uploaderName": "Rick Astley",
                            "views": 1500000000,
                        },
                    ]
                },
                request=req,
            )
        if url == "https://piped.video/api/v1/streams/dQw4w9WgXcQ":
            return httpx.Response(
                200,
                json={
                    "audioStreams": [
                        {"mimeType": "audio/webm", "bitrate": 64000, "url": "https://rr1.googlevideo.com/low.webm"},
                        {"mimeType": "audio/mp4", "bitrate": 128000, "url": "https://rr1.googlevideo.com/best.m4a"},
                    ]
                },
                request=req,
            )
        raise AssertionError(f"Unexpected URL: {url}")

    transport_ok = httpx.MockTransport(ok_handler)

    def fake_ok_client(*a, **kw):
        seen_verify.append(kw.get("verify", True))
        return orig_client(transport=transport_ok)

    monkeypatch.setattr(inbox_resolver, "_get_httpx", lambda: type("M", (), {
        "Client": fake_ok_client,
        "TimeoutException": httpx.TimeoutException,
    })())

    resp_ok = client.post("/api/inbox/resolve/spotify", json={"url": "https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT"})
    assert resp_ok.status_code == 200
    assert seen_verify == [True]
    assert resp_ok.json() == {
        "type": "audio",
        "source": "youtube",
        "spotify": {
            "title": "Never Gonna Give You Up",
            "artist": "Rick Astley",
            "album": "Whenever You Need Somebody",
            "cover": "https://i.scdn.co/image/cover640.jpg",
            "duration_ms": 213000,
        },
        "youtube": {
            "video_id": "dQw4w9WgXcQ",
            "title": "Rick Astley - Never Gonna Give You Up",
            "duration_ms": 214000,
            "audio_url": "https://rr1.googlevideo.com/best.m4a",
            "confidence": "high",
        },
    }


def test_spotify_returns_no_youtube_match_or_timeout_with_spotify_metadata(monkeypatch) -> None:
    _bypass_auth(monkeypatch)
    inbox_resolver._reset_spotify_token_cache()
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "sp_test_id")
    monkeypatch.setenv("SPOTIFY_CLIENT_SECRET", "sp_test_secret")
    client = make_test_client(api.app)

    orig_client = httpx.Client

    def mismatch_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url == "https://accounts.spotify.com/api/token":
            return httpx.Response(200, json={"access_token": "sp_tok_123", "expires_in": 3600}, request=req)
        if url == "https://api.spotify.com/v1/tracks/5XeFesFbtLpXzIVDNQP22n":
            return httpx.Response(
                200,
                json={
                    "name": "I Wanna Be Yours",
                    "duration_ms": 183000,
                    "artists": [{"name": "Arctic Monkeys"}],
                    "album": {"name": "AM", "images": [{"url": "https://i.scdn.co/image/am.jpg", "width": 640}]},
                },
                request=req,
            )
        if url.startswith("https://piped.video/api/v1/search?"):
            # Duration diff > 5s (220s vs 183s) -> must NOT match as audio
            return httpx.Response(
                200,
                json={"items": [{"title": "Live Extended", "duration": 220, "url": "/watch?v=12345678901", "uploaderName": "Arctic Monkeys", "views": 100000}]},
                request=req,
            )
        raise AssertionError(f"Unexpected URL: {url}")

    transport_mismatch = httpx.MockTransport(mismatch_handler)
    monkeypatch.setattr(inbox_resolver, "_get_httpx", lambda: type("M", (), {
        "Client": lambda *a, **kw: orig_client(transport=transport_mismatch),
        "TimeoutException": httpx.TimeoutException,
    })())

    resp_nm = client.post("/api/inbox/resolve/spotify", json={"url": "https://open.spotify.com/track/5XeFesFbtLpXzIVDNQP22n"})
    assert resp_nm.status_code == 200
    assert resp_nm.json() == {
        "type": "unsupported",
        "reason": "no_youtube_match",
        "message": "This Spotify link cannot be previewed directly. Open in Spotify instead.",
        "fallback": "open_in_spotify",
        "spotify": {
            "title": "I Wanna Be Yours",
            "artist": "Arctic Monkeys",
            "album": "AM",
            "cover": "https://i.scdn.co/image/am.jpg",
            "duration_ms": 183000,
        },
    }

    # Timeout / 5xx on Piped -> upstream_timeout preserving Spotify metadata
    def piped_5xx_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url.startswith("https://api.spotify.com/v1/tracks/"):
            return httpx.Response(
                200,
                json={"name": "I Wanna Be Yours", "duration_ms": 183000, "artists": [{"name": "Arctic Monkeys"}], "album": {"name": "AM", "images": []}},
                request=req,
            )
        return httpx.Response(503, text="piped unavailable", request=req)

    transport_5xx = httpx.MockTransport(piped_5xx_handler)
    monkeypatch.setattr(inbox_resolver, "_get_httpx", lambda: type("M", (), {
        "Client": lambda *a, **kw: orig_client(transport=transport_5xx),
        "TimeoutException": httpx.TimeoutException,
    })())

    resp_to = client.post("/api/inbox/resolve/spotify", json={"url": "https://open.spotify.com/track/5XeFesFbtLpXzIVDNQP22n"})
    assert resp_to.status_code == 200
    assert resp_to.json()["type"] == "unsupported"
    assert resp_to.json()["reason"] == "upstream_timeout"
    assert resp_to.json()["fallback"] == "open_in_spotify"
    assert resp_to.json()["spotify"]["title"] == "I Wanna Be Yours"
    assert ("POST", "/api/inbox/resolve/twitter") in security.GUEST_ALLOWED_ROUTES
    assert ("POST", "/api/inbox/resolve/instagram") in security.GUEST_ALLOWED_ROUTES
    assert ("POST", "/api/inbox/resolve/spotify") in security.GUEST_ALLOWED_ROUTES
    assert ("GET", "/api/inbox/download/instagram") in security.GUEST_ALLOWED_ROUTES


def test_twitter_syndication_merges_quoted_tweet_media_and_ignores_tombstone() -> None:
    quoted_payload = {
        "__typename": "Tweet",
        "text": "Look at this clip",
        "quoted_tweet": {
            "__typename": "Tweet",
            "mediaDetails": [
                {
                    "type": "video",
                    "media_url_https": "https://pbs.twimg.com/media/quoted_poster.jpg",
                    "video_info": {
                        "duration_millis": 12500,
                        "variants": [
                            {"content_type": "video/mp4", "bitrate": 832000, "url": "https://video.twimg.com/ext_tw_video/1/pu/vid/avc1/640x360/quoted.mp4"},
                            {"content_type": "video/mp4", "bitrate": 2176000, "url": "https://video.twimg.com/ext_tw_video/1/pu/vid/avc1/1280x720/quoted.mp4"},
                        ],
                    },
                }
            ],
        },
    }
    parsed = inbox_resolver.parse_twitter_syndication_payload(quoted_payload)
    assert parsed is not None
    assert parsed["type"] == "video"
    assert parsed["thumbnail"] == "https://pbs.twimg.com/media/quoted_poster.jpg"
    assert parsed["duration_ms"] == 12500
    assert [v["quality"] for v in parsed["variants"]] == ["720p", "360p"]

    # Duplicate URL between parent and quoted_tweet is deduplicated
    dup_payload = {
        "mediaDetails": [
            {
                "video_info": {
                    "variants": [
                        {"content_type": "video/mp4", "bitrate": 832000, "url": "https://video.twimg.com/ext_tw_video/1/pu/vid/avc1/640x360/same.mp4"},
                    ]
                }
            }
        ],
        "quoted_tweet": {
            "video": {
                "variants": [
                    {"type": "video/mp4", "bitrate": 832000, "src": "https://video.twimg.com/ext_tw_video/1/pu/vid/avc1/640x360/same.mp4"},
                ]
            }
        },
    }
    parsed_dup = inbox_resolver.parse_twitter_syndication_payload(dup_payload)
    assert parsed_dup is not None
    assert len(parsed_dup["variants"]) == 1

    tombstone_payload = {"__typename": "TweetTombstone", "tombstone": {"text": {"text": "This Post is unavailable."}}}
    assert inbox_resolver.parse_twitter_syndication_payload(tombstone_payload) is None

