"""
Inbox media link resolution endpoints for X/Twitter, Instagram, and Spotify.

Mirrors public embed / syndication extraction paths cleanly without proxying
media bytes except on `/api/inbox/download/instagram` when `Referer` is needed.
"""

from __future__ import annotations

import html
import json
import logging
import math
import re
import warnings
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.responses import StreamingResponse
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
_DIM_IN_URL_RE = re.compile(r"/(\d{2,4})x(\d{2,4})/")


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

    top_video = payload.get("video") if isinstance(payload.get("video"), dict) else None
    if top_video:
        thumbnail = str(top_video.get("poster") or "").strip() or None
        raw_dur = top_video.get("durationMs")
        if isinstance(raw_dur, (int, float)) and raw_dur > 0:
            duration_ms = int(raw_dur)

    media_details = payload.get("mediaDetails")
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


def _extract_balanced_json_object(source: str, key_marker: str) -> Optional[Dict[str, Any]]:
    idx = source.find(key_marker)
    if idx < 0:
        return None
    brace_start = source.find("{", idx + len(key_marker))
    if brace_start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(source[brace_start:])
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None


def _extract_context_json_media(raw_html: str) -> Optional[Dict[str, Any]]:
    match = re.search(r'"contextJSON"\s*:\s*"((?:\\.|[^"\\])*)"', raw_html)
    if not match:
        return None
    try:
        unescaped = json.loads('"' + match.group(1) + '"')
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
    for tag_match in re.finditer(r"<img\b([^>]+)>", raw_html, re.IGNORECASE):
        attrs = tag_match.group(1)
        if not re.search(r'class=["\'][^"\']*EmbeddedMediaImage[^"\']*["\']', attrs, re.IGNORECASE):
            continue
        src_match = re.search(r'src=["\']([^"\']+)["\']', attrs, re.IGNORECASE)
        if src_match:
            return html.unescape(src_match.group(1)).strip()
    return ""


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
                return {"type": "carousel", "items": items, "requires_referer": True}

        video_url = str(media.get("video_url") or "").strip()
        display_url = str(media.get("display_url") or "").strip() or None
        if video_url:
            return {
                "type": "video",
                "url": video_url,
                "thumbnail": display_url,
                "requires_referer": True,
            }
        if display_url and not is_video_post:
            return {
                "type": "image",
                "url": display_url,
                "requires_referer": True,
            }

    # Lightweight HTML fallback inside embed/captioned when JSON is omitted (single-photo posts)
    video_match = re.search(r'<video[^>]+src=["\']([^"\']+)["\']', raw_html, re.IGNORECASE)
    vid_src = html.unescape(video_match.group(1)).strip() if video_match else ""
    img_src = _extract_embedded_media_image(raw_html)
    if vid_src.startswith("http") and "rsrc.php" not in vid_src:
        return {
            "type": "video",
            "url": vid_src,
            "thumbnail": img_src if img_src.startswith("http") else None,
            "requires_referer": True,
        }
    if not is_video_post and img_src.startswith("http") and "rsrc.php" not in img_src:
        return {
            "type": "image",
            "url": img_src,
            "requires_referer": True,
        }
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


def _extract_spotify_audio_fields(payload: Any) -> Optional[Dict[str, str]]:
    if not isinstance(payload, dict):
        return None
    nested = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    raw_mp3 = (
        payload.get("download")
        or nested.get("download")
        or payload.get("mp3")
        or nested.get("mp3")
        or payload.get("audio_url")
        or nested.get("audio_url")
        or payload.get("url")
        or nested.get("url")
        or ""
    )
    mp3_url = str(raw_mp3).strip()
    if not (mp3_url.startswith("https://") or mp3_url.startswith("http://")):
        return None
    raw_title = payload.get("title") or nested.get("title") or ""
    raw_artist = payload.get("artist") or nested.get("artist") or payload.get("artists") or nested.get("artists") or ""
    if isinstance(raw_artist, list):
        parts = []
        for entry in raw_artist:
            if isinstance(entry, dict):
                name = str(entry.get("name") or "").strip()
                if name:
                    parts.append(name)
            else:
                text = str(entry or "").strip()
                if text:
                    parts.append(text)
        artist = ", ".join(parts)
    else:
        artist = str(raw_artist).strip()
    return {
        "type": "audio",
        "url": mp3_url,
        "title": str(raw_title).strip(),
        "artist": artist,
    }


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
        raise HTTPException(status_code=502 if resp.status_code >= 500 else 404, detail="no_media")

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
    if not _is_allowed_ig_cdn_url(url):
        raise HTTPException(status_code=400, detail="Unsupported Instagram CDN URL")

    hx = _get_httpx()
    client = hx.AsyncClient(timeout=hx.Timeout(connect=8.0, read=30.0, write=10.0, pool=8.0), follow_redirects=False)
    try:
        req = client.build_request(
            "GET",
            url,
            headers={
                "User-Agent": _BROWSER_USER_AGENT,
                "Referer": "https://www.instagram.com/",
            },
        )
        resp = await client.send(req, stream=True)
    except Exception as exc:
        await client.aclose()
        logger.warning("inbox.download.instagram stream init failed err=%s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="Upstream download failed") from exc

    if resp.status_code in (301, 302, 303, 307, 308):
        loc = (resp.headers.get("location") or "").strip()
        await resp.aclose()
        if not _is_allowed_ig_cdn_url(loc):
            await client.aclose()
            raise HTTPException(status_code=400, detail="Blocked redirect target")
        req2 = client.build_request(
            "GET",
            loc,
            headers={"User-Agent": _BROWSER_USER_AGENT, "Referer": "https://www.instagram.com/"},
        )
        resp = await client.send(req2, stream=True)

    if resp.status_code not in (200, 206):
        status = resp.status_code
        await resp.aclose()
        await client.aclose()
        logger.warning("inbox.download.instagram upstream status=%s", status)
        raise HTTPException(status_code=502 if status >= 500 else status, detail="Upstream download unavailable")

    content_type = resp.headers.get("content-type") or "application/octet-stream"
    headers = {"Cache-Control": "no-store"}
    if resp.headers.get("content-length"):
        headers["Content-Length"] = resp.headers["content-length"]

    async def _iter_bytes():
        try:
            async for chunk in resp.aiter_bytes(chunk_size=65536):
                yield chunk
        finally:
            await resp.aclose()
            await client.aclose()

    return StreamingResponse(_iter_bytes(), status_code=resp.status_code, media_type=content_type, headers=headers)


@router.post("/resolve/spotify", dependencies=[Depends(security.require_api_auth)])
def resolve_spotify(body: ResolveUrlRequest, response: Response) -> Dict[str, Any]:
    clean_url, path = _normalize_http_url(body.url, _SPOTIFY_HOSTS, "Spotify")
    match = _SPOTIFY_TRACK_RE.search(path)
    track_id = match.group(1) if match else "unknown"

    hx = _get_httpx()
    try:
        # gleeze upstream has a broken cert; verification disabled for this host only per known issue.
        logger.warning(
            "WARNING: Spotify resolver — TLS verification disabled for gleeze upstream "
            "(cert is *.up.railway.app, hostname mismatch)."
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with hx.Client(verify=False, timeout=15.0, follow_redirects=True) as client:
                resp = client.get(
                    "https://spotifydl-api.gleeze.com/spotifydl",
                    params={"url": clean_url},
                    headers={"User-Agent": _BROWSER_USER_AGENT, "Accept": "application/json"},
                )
        if resp.status_code == 200:
            extracted = _extract_spotify_audio_fields(resp.json())
            if extracted is not None:
                logger.info("inbox.resolve.spotify ok track_id=%s", track_id)
                response.headers["Cache-Control"] = "private, max-age=120"
                return extracted
        logger.info(
            "inbox.resolve.spotify unavailable track_id=%s status=%s",
            track_id,
            resp.status_code,
        )
    except Exception as exc:
        logger.info(
            "inbox.resolve.spotify unavailable track_id=%s err=%s",
            track_id,
            type(exc).__name__,
        )

    response.headers["Cache-Control"] = "no-store"
    return {
        "type": "unsupported",
        "reason": "spotify_api_unavailable",
        "fallback": "open_in_browser",
    }
