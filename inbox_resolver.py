"""
Inbox media link resolution endpoints for X/Twitter, Instagram, and Spotify.

Mirrors public embed / syndication extraction paths cleanly without proxying
media bytes.
"""

from __future__ import annotations

import html
import ipaddress
import json
import logging
import math
import os
import re
import socket
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urljoin, urlsplit

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

import security

logger = logging.getLogger("laterbox_inbox_resolver")

router = APIRouter(prefix="/api/inbox", tags=["inbox"])

_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0.0.0 Safari/537.36"
)
_IG_EMBED_USER_AGENT = "Mozilla/5.0"

_TWITTER_HOSTS = {
    "x.com",
    "www.x.com",
    "mobile.x.com",
    "twitter.com",
    "www.twitter.com",
    "mobile.twitter.com",
    "fxtwitter.com",
    "www.fxtwitter.com",
    "vxtwitter.com",
    "www.vxtwitter.com",
    "fixupx.com",
    "www.fixupx.com",
}
_INSTAGRAM_HOSTS = {
    "instagram.com",
    "www.instagram.com",
    "m.instagram.com",
    "ddinstagram.com",
    "www.ddinstagram.com",
    "instagr.am",
    "www.instagr.am",
}
_SPOTIFY_HOSTS = {
    "open.spotify.com",
    "spotify.link",
    "play.spotify.com",
}
_IG_CDN_HOST_SUFFIXES = (
    ".cdninstagram.com",
    ".fbcdn.net",
)

_TWEET_ID_RE = re.compile(r"/(?:status|statuses)/(\d{1,30})")
_IG_SHORTCODE_RE = re.compile(r"/(?:p|reel|reels|tv|share/(?:p|reel))/([A-Za-z0-9_-]{4,40})")
_SPOTIFY_TRACK_RE = re.compile(r"/(?:intl-[A-Za-z-]+/)?track/([A-Za-z0-9]{10,40})")
_YOUTUBE_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_DIM_IN_URL_RE = re.compile(r"/(\d{2,4})x(\d{2,4})/")

_SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"
_SPOTIFY_TRACK_API_BASE = "https://api.spotify.com/v1/tracks"
_DEFAULT_PIPED_API_BASE = "https://piped.video/api/v1"
_SPOTIFY_API_TIMEOUT_SEC = 5.0
_PIPED_TIMEOUT_SEC = 8.0

_spotify_token_lock = threading.Lock()
_spotify_cached_token: str = ""
_spotify_cached_token_expires_at: float = 0.0


def _get_httpx():
    mod = globals().get("httpx")
    if mod is None:
        import httpx as _httpx
        globals()["httpx"] = _httpx
        return _httpx
    return mod


def __getattr__(name: str):
    if name == "httpx":
        return _get_httpx()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class ResolveUrlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=8, max_length=2048)


def _is_public_global_host(host: str) -> bool:
    clean = (host or "").strip().lower().rstrip(".")
    if not clean or clean == "localhost":
        return False
    try:
        ip = ipaddress.ip_address(clean)
        return ip.is_global
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(clean, None, type=socket.SOCK_STREAM)
    except OSError:
        return False
    if not infos:
        return False
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            return False
        try:
            ip = ipaddress.ip_address(sockaddr[0])
        except ValueError:
            return False
        if not ip.is_global:
            return False
    return True


def _resolve_spotify_short_url(clean_url: str, client: Any) -> str:
    """Follow at most 3 redirects for allowlisted Spotify shortener URLs without SSRF."""
    current = clean_url
    for _ in range(4):
        parsed = urlsplit(current)
        host = (parsed.hostname or "").lower()
        if parsed.scheme.lower() not in ("http", "https") or host not in _SPOTIFY_HOSTS:
            return ""
        if not _is_public_global_host(host):
            return ""
        resp = client.head(
            current,
            headers={"User-Agent": _BROWSER_USER_AGENT},
            timeout=_SPOTIFY_API_TIMEOUT_SEC,
            follow_redirects=False,
        )
        if resp.status_code not in (301, 302, 303, 307, 308):
            return str(resp.url)
        location = (resp.headers.get("location") or "").strip()
        if not location:
            return str(resp.url)
        next_url = urljoin(current, location)
        next_parsed = urlsplit(next_url)
        next_host = (next_parsed.hostname or "").lower()
        if next_parsed.scheme.lower() not in ("http", "https") or next_host not in _SPOTIFY_HOSTS:
            return ""
        current = next_url
    return current


def _normalize_http_url(raw_url: str, allowed_hosts: set[str], label: str) -> Tuple[str, str]:
    clean = (raw_url or "").strip()
    parsed = urlsplit(clean)
    if parsed.scheme.lower() not in ("http", "https"):
        raise HTTPException(status_code=400, detail=f"Invalid {label} URL scheme")
    host = (parsed.hostname or "").lower()
    if host not in allowed_hosts:
        raise HTTPException(status_code=400, detail=f"Unsupported {label} host")
    return clean, parsed.path or ""


def compute_twitter_syndication_token(tweet_id: str) -> str:
    """Replicate Twitter/X embed syndication token: ((id / 1e15) * pi).toString(36).replace(/(0+|\\.)/g, '')."""
    val = (int(tweet_id) / 1e15) * math.pi
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    int_part = int(val)
    frac_part = val - int_part
    if int_part == 0:
        int_str = "0"
    else:
        buf = []
        n = int_part
        while n > 0:
            buf.append(digits[n % 36])
            n //= 36
        int_str = "".join(reversed(buf))
    frac_buf = []
    f = frac_part
    for _ in range(14):
        f *= 36
        d = int(f)
        frac_buf.append(digits[d])
        f -= d
    raw = f"{int_str}.{''.join(frac_buf)}"
    return re.sub(r"(0+|\.)", "", raw)


def _infer_quality_label(url: str, bitrate: Optional[int]) -> Tuple[int, str]:
    match = _DIM_IN_URL_RE.search(url or "")
    if match:
        w, h = int(match.group(1)), int(match.group(2))
        short_edge = min(w, h)
        return short_edge, f"{short_edge}p"
    if bitrate is not None:
        if bitrate >= 2_000_000:
            return 720, "720p"
        if bitrate >= 700_000:
            return 480, "480p"
        return 360, "360p"
    return 0, "video"


def parse_twitter_syndication_payload(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    raw_variants: List[Dict[str, Any]] = []
    seen_urls: set[str] = set()
    thumbnail: Optional[str] = None
    duration_ms: Optional[int] = None

    def _collect_from_tweet_node(node: Dict[str, Any]) -> None:
        nonlocal thumbnail, duration_ms
        top_video = node.get("video") if isinstance(node.get("video"), dict) else None
        if top_video:
            if not thumbnail:
                thumbnail = str(top_video.get("poster") or "").strip() or None
            if duration_ms is None:
                raw_dur = top_video.get("durationMs")
                if isinstance(raw_dur, (int, float)) and raw_dur > 0:
                    duration_ms = int(raw_dur)

        media_details = node.get("mediaDetails")
        if isinstance(media_details, list):
            for item in media_details:
                if not isinstance(item, dict):
                    continue
                if not thumbnail:
                    cand_thumb = str(item.get("media_url_https") or "").strip()
                    if cand_thumb:
                        thumbnail = cand_thumb
                v_info = item.get("video_info")
                if not isinstance(v_info, dict):
                    continue
                if duration_ms is None and isinstance(v_info.get("duration_millis"), (int, float)):
                    duration_ms = int(v_info["duration_millis"])
                for v in v_info.get("variants") or []:
                    if not isinstance(v, dict):
                        continue
                    ctype = str(v.get("content_type") or "").lower()
                    v_url = str(v.get("url") or "").strip()
                    if "mp4" not in ctype or not v_url.startswith("http") or v_url in seen_urls:
                        continue
                    seen_urls.add(v_url)
                    bitrate = int(v["bitrate"]) if isinstance(v.get("bitrate"), (int, float)) else None
                    height_hint, quality = _infer_quality_label(v_url, bitrate)
                    raw_variants.append({
                        "url": v_url,
                        "bitrate": bitrate,
                        "quality": quality,
                        "_sort_h": height_hint,
                    })

        if top_video:
            for v in top_video.get("variants") or []:
                if not isinstance(v, dict):
                    continue
                ctype = str(v.get("type") or v.get("content_type") or "").lower()
                v_url = str(v.get("src") or v.get("url") or "").strip()
                if "mp4" not in ctype or not v_url.startswith("http") or v_url in seen_urls:
                    continue
                seen_urls.add(v_url)
                bitrate = int(v["bitrate"]) if isinstance(v.get("bitrate"), (int, float)) else None
                height_hint, quality = _infer_quality_label(v_url, bitrate)
                raw_variants.append({
                    "url": v_url,
                    "bitrate": bitrate,
                    "quality": quality,
                    "_sort_h": height_hint,
                })

    _collect_from_tweet_node(payload)
    quoted_tweet = payload.get("quoted_tweet")
    if isinstance(quoted_tweet, dict):
        _collect_from_tweet_node(quoted_tweet)

    if not raw_variants:
        return None

    raw_variants.sort(key=lambda item: (item.get("bitrate") or 0, item.get("_sort_h") or 0), reverse=True)
    variants = [
        {"url": item["url"], "bitrate": item["bitrate"], "quality": item["quality"]}
        for item in raw_variants
    ]
    return {
        "type": "video",
        "variants": variants,
        "thumbnail": thumbnail,
        "duration_ms": duration_ms,
    }


_JSON_DECODER = json.JSONDecoder()
_IMG_TAG_RE = re.compile(r"<img\b([^>]+)>", re.IGNORECASE)
_EMBEDDED_MEDIA_CLASS_RE = re.compile(r'class=["\'][^"\']*EmbeddedMediaImage[^"\']*["\']', re.IGNORECASE)
_SRC_ATTR_RE = re.compile(r'src=["\']([^"\']+)["\']', re.IGNORECASE)


def _extract_balanced_json_object(source: str, key_marker: str) -> Optional[Dict[str, Any]]:
    idx = source.find(key_marker)
    if idx < 0:
        return None
    brace_start = source.find("{", idx + len(key_marker))
    if brace_start < 0:
        return None
    try:
        obj, _ = _JSON_DECODER.raw_decode(source, brace_start)
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None


def _extract_context_json_media(raw_html: str) -> Optional[Dict[str, Any]]:
    key_idx = raw_html.find('"contextJSON"')
    if key_idx < 0:
        return None
    colon_idx = raw_html.find(":", key_idx + 13)
    if colon_idx < 0:
        return None
    quote_idx = raw_html.find('"', colon_idx + 1)
    if quote_idx < 0:
        return None
    try:
        unescaped, _ = _JSON_DECODER.raw_decode(raw_html, quote_idx)
        if not isinstance(unescaped, str):
            return None
        parsed = json.loads(unescaped)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    gql = parsed.get("gql_data")
    if isinstance(gql, dict) and isinstance(gql.get("shortcode_media"), dict):
        return gql["shortcode_media"]
    return None


def _extract_embedded_media_image(raw_html: str) -> str:
    for tag_match in _IMG_TAG_RE.finditer(raw_html):
        attrs = tag_match.group(1)
        if not _EMBEDDED_MEDIA_CLASS_RE.search(attrs):
            continue
        src_match = _SRC_ATTR_RE.search(attrs)
        if src_match:
            return html.unescape(src_match.group(1)).strip()
    return ""


_IG_DIRECT_DOWNLOAD_HEADERS = {"Referer": "https://www.instagram.com/"}


def _with_ig_headers(payload: Dict[str, Any]) -> Dict[str, Any]:
    payload["download_headers"] = dict(_IG_DIRECT_DOWNLOAD_HEADERS)
    return payload


def parse_instagram_embed_html(raw_html: str) -> Optional[Dict[str, Any]]:
    if not raw_html:
        return None

    media = (
        _extract_context_json_media(raw_html)
        or _extract_balanced_json_object(raw_html, '"shortcode_media":')
        or _extract_balanced_json_object(raw_html, '"xdt_shortcode_media":')
    )
    if media is None:
        gql = _extract_balanced_json_object(raw_html, '"gql_data":')
        if isinstance(gql, dict) and isinstance(gql.get("shortcode_media"), dict):
            media = gql["shortcode_media"]

    is_video_post = False
    if isinstance(media, dict):
        is_video_post = bool(media.get("is_video"))
        sidecar = (media.get("edge_sidecar_to_children") or {}).get("edges")
        if isinstance(sidecar, list) and sidecar:
            items: List[Dict[str, Any]] = []
            for edge in sidecar:
                node = edge.get("node") if isinstance(edge, dict) else None
                if not isinstance(node, dict):
                    continue
                is_vid = bool(node.get("is_video"))
                vid_url = str(node.get("video_url") or "").strip()
                disp_url = str(node.get("display_url") or "").strip()
                if is_vid and vid_url:
                    items.append({"type": "video", "url": vid_url, "thumbnail": disp_url or None})
                elif disp_url and not is_vid:
                    items.append({"type": "image", "url": disp_url, "thumbnail": disp_url})
            if items:
                return _with_ig_headers({"type": "carousel", "items": items, "requires_referer": True})

        video_url = str(media.get("video_url") or "").strip()
        display_url = str(media.get("display_url") or "").strip() or None
        if video_url:
            return _with_ig_headers({
                "type": "video",
                "url": video_url,
                "thumbnail": display_url,
                "requires_referer": True,
            })
        if display_url and not is_video_post:
            return _with_ig_headers({
                "type": "image",
                "url": display_url,
                "requires_referer": True,
            })

    # Lightweight HTML fallback inside embed/captioned when JSON is omitted (single-photo posts)
    video_match = re.search(r'<video[^>]+src=["\']([^"\']+)["\']', raw_html, re.IGNORECASE)
    vid_src = html.unescape(video_match.group(1)).strip() if video_match else ""
    img_src = _extract_embedded_media_image(raw_html)
    if vid_src.startswith("http") and "rsrc.php" not in vid_src:
        return _with_ig_headers({
            "type": "video",
            "url": vid_src,
            "thumbnail": img_src if img_src.startswith("http") else None,
            "requires_referer": True,
        })
    if not is_video_post and img_src.startswith("http") and "rsrc.php" not in img_src:
        return _with_ig_headers({
            "type": "image",
            "url": img_src,
            "requires_referer": True,
        })
    return None


def _is_allowed_ig_cdn_url(raw_url: str) -> bool:
    try:
        parsed = urlsplit((raw_url or "").strip())
    except Exception:
        return False
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    try:
        if parsed.port not in (None, 443):
            return False
    except ValueError:
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return False
    return any(host.endswith(suffix) and len(host) > len(suffix) for suffix in _IG_CDN_HOST_SUFFIXES)


def _get_piped_api_base() -> str:
    configured = (os.environ.get("PIPED_API_BASE_URL") or "").strip().rstrip("/")
    return configured or _DEFAULT_PIPED_API_BASE


def _reset_spotify_token_cache() -> None:
    global _spotify_cached_token, _spotify_cached_token_expires_at
    with _spotify_token_lock:
        _spotify_cached_token = ""
        _spotify_cached_token_expires_at = 0.0


def _extract_youtube_video_id(raw_url: str) -> str:
    clean = (raw_url or "").strip()
    if not clean:
        return ""
    if _YOUTUBE_VIDEO_ID_RE.match(clean):
        return clean
    parsed = urlsplit(clean)
    v_vals = parse_qs(parsed.query).get("v") or []
    if v_vals and _YOUTUBE_VIDEO_ID_RE.match(v_vals[0]):
        return v_vals[0]
    seg = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    if _YOUTUBE_VIDEO_ID_RE.match(seg):
        return seg
    return ""


def _get_spotify_client_credentials_token(client: Any) -> str:
    global _spotify_cached_token, _spotify_cached_token_expires_at
    client_id = (os.environ.get("SPOTIFY_CLIENT_ID") or "").strip()
    client_secret = (os.environ.get("SPOTIFY_CLIENT_SECRET") or "").strip()
    if not client_id or not client_secret:
        raise PermissionError("spotify_credentials_missing")

    now = time.monotonic()
    with _spotify_token_lock:
        if _spotify_cached_token and _spotify_cached_token_expires_at > now + 60.0:
            return _spotify_cached_token

        resp = client.post(
            _SPOTIFY_TOKEN_URL,
            data={"grant_type": "client_credentials"},
            auth=(client_id, client_secret),
            headers={"Accept": "application/json"},
            timeout=_SPOTIFY_API_TIMEOUT_SEC,
        )
        if resp.status_code >= 500:
            raise RuntimeError(f"spotify_token_http_{resp.status_code}")
        if resp.status_code != 200:
            raise ValueError(f"spotify_token_http_{resp.status_code}")

        token_payload = resp.json()
        access_token = str(token_payload.get("access_token") or "").strip()
        if not access_token:
            raise ValueError("spotify_token_missing")
        expires_in = float(token_payload.get("expires_in") or 3600)
        _spotify_cached_token = access_token
        _spotify_cached_token_expires_at = now + min(max(60.0, expires_in), 3000.0)
        return access_token


def _fetch_spotify_track_metadata(track_id: str, client: Any) -> Tuple[Dict[str, Any], List[str]]:
    token = _get_spotify_client_credentials_token(client)
    resp = client.get(
        f"{_SPOTIFY_TRACK_API_BASE}/{track_id}",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        timeout=_SPOTIFY_API_TIMEOUT_SEC,
    )
    if resp.status_code == 401:
        _reset_spotify_token_cache()
        token = _get_spotify_client_credentials_token(client)
        resp = client.get(
            f"{_SPOTIFY_TRACK_API_BASE}/{track_id}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            timeout=_SPOTIFY_API_TIMEOUT_SEC,
        )
    if resp.status_code >= 500:
        raise RuntimeError(f"spotify_track_http_{resp.status_code}")
    if resp.status_code != 200:
        raise ValueError(f"spotify_track_http_{resp.status_code}")

    data = resp.json()
    if not isinstance(data, dict) or not str(data.get("name") or "").strip():
        raise ValueError("spotify_track_invalid_payload")

    artist_names: List[str] = []
    for entry in data.get("artists") or []:
        if isinstance(entry, dict):
            name = str(entry.get("name") or "").strip()
            if name:
                artist_names.append(name)

    album_obj = data.get("album") if isinstance(data.get("album"), dict) else {}
    images = album_obj.get("images") if isinstance(album_obj.get("images"), list) else []
    cover_url = ""
    if images:
        best_img = max(
            (img for img in images if isinstance(img, dict) and img.get("url")),
            key=lambda img: int(img.get("width") or 0),
            default=None,
        )
        if best_img:
            cover_url = str(best_img.get("url") or "").strip()

    duration_ms = int(data.get("duration_ms") or 0)
    spotify_meta = {
        "title": str(data.get("name") or "").strip(),
        "artist": ", ".join(artist_names),
        "album": str(album_obj.get("name") or "").strip(),
        "cover": cover_url,
        "duration_ms": duration_ms,
    }
    return spotify_meta, artist_names


def _select_best_youtube_match(
    items: List[Dict[str, Any]],
    spotify_duration_ms: int,
    artist_names: List[str],
) -> Optional[Dict[str, Any]]:
    if spotify_duration_ms <= 0 or not isinstance(items, list):
        return None
    spotify_duration_sec = spotify_duration_ms / 1000.0
    normalized_artists = [a.lower().strip() for a in artist_names if a.strip()]

    candidates: List[Tuple[int, int, float, Dict[str, Any]]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        video_id = _extract_youtube_video_id(str(item.get("url") or ""))
        if not video_id:
            continue
        raw_dur = item.get("duration")
        if not isinstance(raw_dur, (int, float)) or raw_dur <= 0:
            continue
        diff_sec = abs(float(raw_dur) - spotify_duration_sec)
        if diff_sec > 5.0:
            continue

        uploader = str(item.get("uploaderName") or "").strip()
        uploader_lower = uploader.lower()
        uploader_matches_artist = any(a in uploader_lower for a in normalized_artists) if normalized_artists else False
        raw_views = item.get("views")
        views = int(raw_views) if isinstance(raw_views, (int, float)) and raw_views > 0 else 0
        confidence = "high" if (diff_sec <= 2.0 and uploader_matches_artist) else "medium"
        candidates.append((
            1 if uploader_matches_artist else 0,
            views,
            -diff_sec,
            {
                "video_id": video_id,
                "title": str(item.get("title") or "").strip(),
                "duration_ms": int(round(float(raw_dur) * 1000)),
                "confidence": confidence,
            },
        ))

    if not candidates:
        return None

    candidates.sort(key=lambda row: (row[0], row[1], row[2]), reverse=True)
    return candidates[0][3]


@router.post("/resolve/twitter", dependencies=[Depends(security.require_api_auth)])
def resolve_twitter(body: ResolveUrlRequest, response: Response) -> Dict[str, Any]:
    _, path = _normalize_http_url(body.url, _TWITTER_HOSTS, "X/Twitter")
    match = _TWEET_ID_RE.search(path)
    if not match:
        raise HTTPException(status_code=400, detail="Missing tweet status ID in URL")

    tweet_id = match.group(1)
    tokenless_url = f"https://cdn.syndication.twimg.com/tweet-result?id={tweet_id}"
    tokenized_url = f"https://cdn.syndication.twimg.com/tweet-result?id={tweet_id}&token={compute_twitter_syndication_token(tweet_id)}"
    headers = {"User-Agent": _BROWSER_USER_AGENT, "Accept": "application/json"}

    hx = _get_httpx()
    method_used = "tokenless"
    tokenless_status: Optional[int] = None
    parsed: Optional[Dict[str, Any]] = None
    try:
        with hx.Client(timeout=10.0, follow_redirects=True) as client:
            resp = client.get(tokenless_url, headers=headers)
            tokenless_status = resp.status_code
            if resp.status_code == 200:
                try:
                    payload = resp.json()
                    parsed = parse_twitter_syndication_payload(payload if isinstance(payload, dict) else {})
                except Exception:
                    parsed = None
            if parsed is None and (400 <= resp.status_code < 500 or resp.status_code == 200):
                logger.info(
                    "inbox.resolve.twitter tokenless status=%s no_media_retrying_with_token id=%s",
                    resp.status_code,
                    tweet_id,
                )
                method_used = "tokenized"
                resp = client.get(tokenized_url, headers=headers)
                if resp.status_code == 200:
                    try:
                        payload = resp.json()
                    except Exception as exc:
                        logger.warning("inbox.resolve.twitter invalid json id=%s method=%s", tweet_id, method_used)
                        raise HTTPException(status_code=502, detail="Invalid upstream payload") from exc
                    parsed = parse_twitter_syndication_payload(payload if isinstance(payload, dict) else {})
    except HTTPException:
        raise
    except hx.TimeoutException as exc:
        logger.warning("inbox.resolve.twitter upstream timeout id=%s method=%s", tweet_id, method_used)
        raise HTTPException(status_code=504, detail="Upstream resolution timed out") from exc
    except Exception as exc:
        logger.warning(
            "inbox.resolve.twitter upstream error id=%s method=%s err=%s",
            tweet_id,
            method_used,
            type(exc).__name__,
        )
        raise HTTPException(status_code=502, detail="Upstream resolution failed") from exc

    if 400 <= resp.status_code < 500:
        logger.warning(
            "inbox.resolve.twitter failed_no_media id=%s tokenless_status=%s final_status=%s method=%s",
            tweet_id,
            tokenless_status,
            resp.status_code,
            method_used,
        )
        raise HTTPException(status_code=404, detail="no_media")
    if resp.status_code != 200:
        logger.warning(
            "inbox.resolve.twitter upstream status=%s id=%s method=%s",
            resp.status_code,
            tweet_id,
            method_used,
        )
        raise HTTPException(status_code=502, detail="Upstream resolution unavailable")

    if parsed is None:
        logger.info("inbox.resolve.twitter no_video_variants id=%s method=%s", tweet_id, method_used)
        raise HTTPException(status_code=404, detail="no_media")

    logger.info("inbox.resolve.twitter ok id=%s method=%s variants=%s", tweet_id, method_used, len(parsed["variants"]))
    response.headers["Cache-Control"] = "private, max-age=120"
    return parsed


@router.post("/resolve/instagram", dependencies=[Depends(security.require_api_auth)])
def resolve_instagram(body: ResolveUrlRequest, response: Response) -> Dict[str, Any]:
    _, path = _normalize_http_url(body.url, _INSTAGRAM_HOSTS, "Instagram")
    match = _IG_SHORTCODE_RE.search(path)
    if not match:
        raise HTTPException(status_code=400, detail="Missing Instagram post or reel shortcode in URL")

    shortcode = match.group(1)
    embed_url = f"https://www.instagram.com/p/{shortcode}/embed/captioned/"

    hx = _get_httpx()
    try:
        with hx.Client(timeout=10.0, follow_redirects=True) as client:
            resp = client.get(
                embed_url,
                headers={
                    "User-Agent": _IG_EMBED_USER_AGENT,
                    "Referer": "https://www.instagram.com/",
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "en-US,en;q=0.9",
                },
            )
    except hx.TimeoutException as exc:
        logger.warning("inbox.resolve.instagram upstream timeout shortcode=%s", shortcode)
        raise HTTPException(status_code=504, detail="Upstream resolution timed out") from exc
    except Exception as exc:
        logger.warning("inbox.resolve.instagram upstream error shortcode=%s err=%s", shortcode, type(exc).__name__)
        raise HTTPException(status_code=502, detail="Upstream resolution failed") from exc

    if resp.status_code != 200:
        logger.warning("inbox.resolve.instagram upstream status=%s shortcode=%s", resp.status_code, shortcode)
        if resp.status_code >= 500:
            raise HTTPException(status_code=502, detail="Upstream resolution unavailable")
        raise HTTPException(status_code=404, detail="no_media")

    parsed = parse_instagram_embed_html(resp.text or "")
    if parsed is None:
        logger.warning(
            "inbox.resolve.instagram no_media shortcode=%s status=%s html_len=%s context_json=%s",
            shortcode,
            resp.status_code,
            len(resp.text or ""),
            "contextJSON" in (resp.text or ""),
        )
        raise HTTPException(status_code=404, detail="no_media")

    response.headers["Cache-Control"] = "private, max-age=120"
    return parsed


@router.get("/download/instagram", dependencies=[Depends(security.require_api_auth)])
async def download_instagram_proxy(
    url: str = Query(..., min_length=10, max_length=4096),
):
    """Legacy compatibility redirect to a validated Instagram CDN URL without proxying media bytes."""
    clean_url = url.strip()
    if not _is_allowed_ig_cdn_url(clean_url):
        raise HTTPException(status_code=400, detail="Unsupported Instagram CDN URL")
    return RedirectResponse(url=clean_url, status_code=307, headers={"Cache-Control": "no-store"})


@router.post("/resolve/spotify", dependencies=[Depends(security.require_api_auth)])
def resolve_spotify(body: ResolveUrlRequest, response: Response) -> Dict[str, Any]:
    clean_url, path = _normalize_http_url(body.url, _SPOTIFY_HOSTS, "Spotify")
    match = _SPOTIFY_TRACK_RE.search(path)
    hx = _get_httpx()

    _UNSUPPORTED_MESSAGES = {
        "unsupported_spotify_url": "Only individual Spotify track links can be previewed in Laterbox. Open in Spotify to view albums or playlists.",
        "upstream_timeout": "Spotify took too long to respond. Try again or open in Spotify.",
        "spotify_api_unavailable": "Spotify metadata is temporarily unavailable. Open in Spotify instead.",
        "no_playable_match": "No playable preview was found for this track. Open in Spotify to listen.",
    }

    def _unsupported(reason: str, spotify_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        out: Dict[str, Any] = {
            "type": "unsupported",
            "reason": reason,
            "message": _UNSUPPORTED_MESSAGES.get(reason, "This Spotify link cannot be previewed directly. Open in Spotify instead."),
            "fallback": "open_in_spotify",
        }
        if spotify_meta is not None:
            out["spotify"] = spotify_meta
        return out

    spotify_meta: Optional[Dict[str, Any]] = None
    try:
        with hx.Client(timeout=_PIPED_TIMEOUT_SEC, follow_redirects=False) as client:
            if not match:
                resolved_url = _resolve_spotify_short_url(clean_url, client)
                if resolved_url:
                    resolved_parsed = urlsplit(resolved_url)
                    if (resolved_parsed.hostname or "").lower() in _SPOTIFY_HOSTS:
                        match = _SPOTIFY_TRACK_RE.search(resolved_parsed.path or "")

            if not match:
                logger.info("inbox.resolve.spotify missing_track_id")
                return _unsupported("unsupported_spotify_url")

            track_id = match.group(1)

            # 1. Fetch public Spotify track metadata via client credentials flow (5s timeout)
            try:
                spotify_meta, artist_names = _fetch_spotify_track_metadata(track_id, client)
            except hx.TimeoutException:
                logger.warning("inbox.resolve.spotify spotify_timeout track_id=%s", track_id)
                return _unsupported("upstream_timeout")
            except RuntimeError as exc:
                logger.warning("inbox.resolve.spotify spotify_5xx track_id=%s err=%s", track_id, exc)
                return _unsupported("upstream_timeout")
            except PermissionError:
                logger.warning("inbox.resolve.spotify spotify_credentials_missing track_id=%s", track_id)
                return _unsupported("spotify_api_unavailable")
            except Exception as exc:
                logger.warning("inbox.resolve.spotify spotify_unavailable track_id=%s err=%s", track_id, exc)
                return _unsupported("spotify_api_unavailable")

            # 2. Search YouTube via Piped (8s timeout)
            piped_base = _get_piped_api_base()
            primary_artist = artist_names[0] if artist_names else spotify_meta["artist"]
            search_query = f"{primary_artist} {spotify_meta['title']}".strip()
            try:
                search_resp = client.get(
                    f"{piped_base}/search",
                    params={"q": search_query, "filter": "videos"},
                    headers={"User-Agent": _BROWSER_USER_AGENT, "Accept": "application/json"},
                    timeout=_PIPED_TIMEOUT_SEC,
                )
                if search_resp.status_code >= 500:
                    logger.warning("inbox.resolve.spotify piped_search_5xx track_id=%s status=%s", track_id, search_resp.status_code)
                    return _unsupported("upstream_timeout", spotify_meta)
                if search_resp.status_code != 200:
                    logger.warning("inbox.resolve.spotify piped_search_status track_id=%s status=%s", track_id, search_resp.status_code)
                    return _unsupported("no_youtube_match", spotify_meta)
                search_json = search_resp.json()
                if not isinstance(search_json, dict):
                    return _unsupported("no_youtube_match", spotify_meta)
            except hx.TimeoutException:
                logger.warning("inbox.resolve.spotify piped_search_timeout track_id=%s", track_id)
                return _unsupported("upstream_timeout", spotify_meta)
            except Exception as exc:
                logger.warning("inbox.resolve.spotify piped_search_error track_id=%s err=%s", track_id, type(exc).__name__)
                return _unsupported("no_youtube_match", spotify_meta)

            matched = _select_best_youtube_match(
                items=search_json.get("items") or [],
                spotify_duration_ms=spotify_meta["duration_ms"],
                artist_names=artist_names,
            )
            if matched is None:
                logger.info("inbox.resolve.spotify no_youtube_match track_id=%s", track_id)
                return _unsupported("no_youtube_match", spotify_meta)

            # 3. Resolve best audio stream via Piped streams endpoint (8s timeout)
            video_id = matched["video_id"]
            try:
                stream_resp = client.get(
                    f"{piped_base}/streams/{video_id}",
                    headers={"User-Agent": _BROWSER_USER_AGENT, "Accept": "application/json"},
                    timeout=_PIPED_TIMEOUT_SEC,
                )
                if stream_resp.status_code >= 500:
                    logger.warning("inbox.resolve.spotify piped_streams_5xx track_id=%s video_id=%s status=%s", track_id, video_id, stream_resp.status_code)
                    return _unsupported("upstream_timeout", spotify_meta)
                if stream_resp.status_code != 200:
                    logger.warning("inbox.resolve.spotify piped_streams_status track_id=%s video_id=%s status=%s", track_id, video_id, stream_resp.status_code)
                    return _unsupported("no_youtube_match", spotify_meta)
                stream_json = stream_resp.json()
                if not isinstance(stream_json, dict):
                    return _unsupported("no_youtube_match", spotify_meta)
            except hx.TimeoutException:
                logger.warning("inbox.resolve.spotify piped_streams_timeout track_id=%s video_id=%s", track_id, video_id)
                return _unsupported("upstream_timeout", spotify_meta)
            except Exception as exc:
                logger.warning("inbox.resolve.spotify piped_streams_error track_id=%s video_id=%s err=%s", track_id, video_id, type(exc).__name__)
                return _unsupported("no_youtube_match", spotify_meta)

            audio_streams = [
                s
                for s in (stream_json.get("audioStreams") or [])
                if isinstance(s, dict)
                and str(s.get("mimeType") or "").lower().startswith("audio/")
                and str(s.get("url") or "").strip().startswith(("https://", "http://"))
            ]
            if not audio_streams:
                logger.info("inbox.resolve.spotify no_audio_streams track_id=%s video_id=%s", track_id, video_id)
                return _unsupported("no_youtube_match", spotify_meta)

            def _safe_bitrate(stream_obj: Dict[str, Any]) -> int:
                try:
                    return int(stream_obj.get("bitrate") or 0)
                except (TypeError, ValueError):
                    return 0

            best_stream = max(audio_streams, key=_safe_bitrate)
            audio_url = str(best_stream["url"]).strip()
            logger.info(
                "inbox.resolve.spotify ok track_id=%s video_id=%s confidence=%s",
                track_id,
                video_id,
                matched["confidence"],
            )
            response.headers["Cache-Control"] = "private, max-age=120"
            return {
                "type": "audio",
                "source": "youtube",
                "spotify": spotify_meta,
                "youtube": {
                    "video_id": video_id,
                    "title": matched["title"],
                    "duration_ms": matched["duration_ms"],
                    "audio_url": audio_url,
                    "confidence": matched["confidence"],
                },
            }
    except hx.TimeoutException:
        logger.warning("inbox.resolve.spotify timeout")
        return _unsupported("upstream_timeout", spotify_meta)
    except Exception as exc:
        logger.warning("inbox.resolve.spotify unexpected_error err=%s", type(exc).__name__)
        return _unsupported("upstream_timeout", spotify_meta)
