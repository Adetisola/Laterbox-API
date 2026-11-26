"""Unit tests for /api/inbox/* resolution endpoints (Twitter, Instagram, Spotify) and SSRF-safe Instagram proxy."""

from __future__ import annotations

import json
from typing import Any, Dict

import httpx
from fastapi.testclient import TestClient

import api
import inbox_resolver
import security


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

    client = TestClient(api.app)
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

    client = TestClient(api.app)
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

    client = TestClient(api.app)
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

    client = TestClient(api.app)
    r_vid = client.post("/api/inbox/resolve/instagram", json={"url": "https://www.instagram.com/reel/REEL1/"})
    assert r_vid.status_code == 200
    assert r_vid.json() == {
        "type": "video",
        "url": "https://scontent-sin6-1.cdninstagram.com/v/reel.mp4",
        "thumbnail": "https://scontent-sin6-1.cdninstagram.com/v/thumb.jpg",
        "requires_referer": True,
    }

    r_car = client.post("/api/inbox/resolve/instagram", json={"url": "https://www.instagram.com/p/CARO1/"})
    assert r_car.status_code == 200
    assert r_car.json()["type"] == "carousel"
    assert r_car.json()["requires_referer"] is True
    assert len(r_car.json()["items"]) == 2
    assert r_car.json()["items"][1]["type"] == "video"

    r_img = client.post("/api/inbox/resolve/instagram", json={"url": "https://www.instagram.com/p/PHOT1/"})
    assert r_img.status_code == 200
    assert r_img.json() == {
        "type": "image",
        "url": "https://scontent.cdninstagram.com/solo.jpg&ccb=7-5",
        "requires_referer": True,
    }

    r_blk = client.post("/api/inbox/resolve/instagram", json={"url": "https://www.instagram.com/reel/BLKD1/"})
    assert r_blk.status_code == 404
    assert r_blk.json()["detail"] == "no_media"


def test_instagram_download_proxy_enforces_cdn_allowlist_and_adds_referer(monkeypatch) -> None:
    _bypass_auth(monkeypatch)

    client = TestClient(api.app)
    bad_host = client.get("/api/inbox/download/instagram", params={"url": "https://evil.example.com/payload.mp4"})
    assert bad_host.status_code == 400

    ssrf_metadata = client.get("/api/inbox/download/instagram", params={"url": "http://169.254.169.254/"})
    assert ssrf_metadata.status_code == 400

    ssrf_https_metadata = client.get("/api/inbox/download/instagram", params={"url": "https://169.254.169.254/latest/meta-data/"})
    assert ssrf_https_metadata.status_code == 400

    non_cdn_ig = client.get("/api/inbox/download/instagram", params={"url": "https://www.instagram.com/p/ABC123/"})
    assert non_cdn_ig.status_code == 400

    bad_scheme = client.get("/api/inbox/download/instagram", params={"url": "http://scontent.cdninstagram.com/v.mp4"})
    assert bad_scheme.status_code == 400

    seen_headers: dict[str, str] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(req.headers))
        return httpx.Response(
            200,
            content=b"FAKE_MP4_BYTES",
            headers={"Content-Type": "video/mp4", "Content-Length": "14"},
            request=req,
        )

    transport = httpx.MockTransport(handler)
    orig_async = httpx.AsyncClient
    monkeypatch.setattr(inbox_resolver, "_get_httpx", lambda: type("M", (), {
        "AsyncClient": lambda *a, **kw: orig_async(transport=transport),
        "Timeout": httpx.Timeout,
    })())

    ok = client.get("/api/inbox/download/instagram", params={"url": "https://scontent-sin6-1.cdninstagram.com/v/clip.mp4"})
    assert ok.status_code == 200
    assert ok.content == b"FAKE_MP4_BYTES"
    assert ok.headers["content-type"].startswith("video/mp4")
    assert ok.headers["cache-control"] == "no-store"
    assert seen_headers.get("referer") == "https://www.instagram.com/"

    ok_fb = client.get("/api/inbox/download/instagram", params={"url": "https://video-sin6-1.xx.fbcdn.net/v/clip.mp4"})
    assert ok_fb.status_code == 200


def test_spotify_returns_audio_when_available_and_clean_fallback_on_failure(monkeypatch) -> None:
    _bypass_auth(monkeypatch)
    client = TestClient(api.app)

    orig_client = httpx.Client
    seen_verify: list[object] = []

    def ok_handler(req: httpx.Request) -> httpx.Response:
        assert str(req.url).startswith("https://spotifydl-api.gleeze.com/spotifydl?")
        return httpx.Response(
            200,
            json={"download": "https://cdn.gleeze.com/track.mp3", "title": "Nightcall", "artist": "Kavinsky"},
            request=req,
        )

    transport_ok = httpx.MockTransport(ok_handler)

    def fake_ok_client(*a, **kw):
        seen_verify.append(kw.get("verify", True))
        return orig_client(transport=transport_ok)

    monkeypatch.setattr(inbox_resolver, "_get_httpx", lambda: type("M", (), {
        "Client": fake_ok_client,
        "TimeoutException": httpx.TimeoutException,
    })())

    resp_ok = client.post("/api/inbox/resolve/spotify", json={"url": "https://open.spotify.com/track/5XeFesFbtLpXzIVDNQP22n"})
    assert resp_ok.status_code == 200
    assert seen_verify == [False]
    assert resp_ok.json() == {
        "type": "audio",
        "url": "https://cdn.gleeze.com/track.mp3",
        "title": "Nightcall",
        "artist": "Kavinsky",
    }

    def fail_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unavailable", request=req)

    transport_fail = httpx.MockTransport(fail_handler)
    monkeypatch.setattr(inbox_resolver, "_get_httpx", lambda: type("M", (), {
        "Client": lambda *a, **kw: orig_client(transport=transport_fail),
        "TimeoutException": httpx.TimeoutException,
    })())

    resp = client.post("/api/inbox/resolve/spotify", json={"url": "https://open.spotify.com/track/5XeFesFbtLpXzIVDNQP22n"})
    assert resp.status_code == 200
    assert resp.json() == {
        "type": "unsupported",
        "reason": "spotify_api_unavailable",
        "fallback": "open_in_browser",
    }
    assert ("POST", "/api/inbox/resolve/twitter") in security.GUEST_ALLOWED_ROUTES
    assert ("POST", "/api/inbox/resolve/instagram") in security.GUEST_ALLOWED_ROUTES
    assert ("POST", "/api/inbox/resolve/spotify") in security.GUEST_ALLOWED_ROUTES
    assert ("GET", "/api/inbox/download/instagram") in security.GUEST_ALLOWED_ROUTES
