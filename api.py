import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import sys
import threading
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response

import proxy_config
import security

logger = logging.getLogger("moviebox_api")

try:
    from curl_cffi import requests as cr
except Exception:
    cr = None

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_DISABLE_DOCS = security.is_truthy_env("MOVIEBOX_DISABLE_DOCS", default=False)

app = FastAPI(
    title="MovieBox 1080p API",
    description="REST API for MovieBox with 1080p Stream & Subtitle Extraction",
    version="2.5.0",
    docs_url=None if _DISABLE_DOCS else "/docs",
    redoc_url=None if _DISABLE_DOCS else "/redoc",
    openapi_url=None if _DISABLE_DOCS else "/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=security.get_cors_origins(),
    allow_methods=["GET", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Firebase-AppCheck"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next) -> Response:
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    if getattr(request.state, "legacy_auth_deprecated", False):
        response.headers.setdefault("Deprecation", "true")
    return response

SECRET_KEY_DEFAULT_B64 = "NzZpUmwwN3MweFNOOWpxbUVXQXQ3OUVCSlp1bElRSXNWNjRGWnIyTw=="
SECRET_KEY_ALT_B64 = "WHFuMm5uTzQxL0w5Mm8xaXVYaFNMSFRiWHZZNFo1Wlo2Mm04bVNMQQ=="
MODERN_USER_AGENT = "com.community.mbox.in/50020130 (Linux; U; Android 14; en_IN; Pixel 8; Build/UD1A.230803.041; Cronet/145.0.7582.0)"
WEB_USER_AGENT = "Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/154.0.0.0 Mobile Safari/537.36"
API_BASE = "https://h5-api.aoneroom.com/wefeed-h5api-bff"
NATIVE_API_BASE = "https://api3.aoneroom.com"
BOOTSTRAP_HOST = "https://apig.inmoviebox.com"
BOOTSTRAP_URL = f"{BOOTSTRAP_HOST}/wefeed-mobile-bff/tab/ranking-list?tabId=0&categoryType=4516404531735022304&page=1&perPage=1"

WEB_DOMAINS = [
    "https://123moviesfree.club",
    "https://movie-box.co",
    "https://movieboxonline.net",
    "https://sflix.film",
    "https://h5-api.aoneroom.com",
    "https://netnaija.film",
    "https://movieboxhd.net",
]

def _b64decode(s: str) -> bytes:
    s = s.replace("-", "+").replace("_", "/")
    s += "=" * (-len(s) % 4)
    return base64.b64decode(s)

def get_secret_bytes(use_alt_key: bool = False) -> bytes:
    outer = SECRET_KEY_ALT_B64 if use_alt_key else SECRET_KEY_DEFAULT_B64
    inner = _b64decode(outer).decode("utf-8")
    return _b64decode(inner)

def md5_hex(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()

def generate_device_id() -> str:
    return secrets.token_hex(16)

def generate_x_client_token(timestamp: int) -> str:
    ts_str = str(timestamp)
    reversed_ts = ts_str[::-1].encode("utf-8")
    return f"{ts_str},{md5_hex(reversed_ts)}"

def generate_client_info(device_id: str) -> str:
    return json.dumps(
        {
            "package_name": "com.community.mbox.in",
            "version_name": "4.0.03.0920.03",
            "version_code": 50020130,
            "os": "android",
            "os_version": "14",
            "device_id": device_id,
            "install_store": "official",
            "gaid": "1b2212c1-dadf-43c3-a0c8-bd6ce48ae22d",
            "brand": "Google",
            "model": "Pixel 8",
            "system_language": "en",
            "net": "NETWORK_WIFI",
            "region": "IN",
            "timezone": "Asia/Calcutta",
            "sp_code": "",
        },
        separators=(",", ":"),
    )

def build_canonical_string(method: str, accept: str | None, content_type: str | None, url: str, body: str | None, timestamp: int) -> str:
    parsed = urlsplit(url)
    path = parsed.path or "/"
    if parsed.query:
        pairs = []
        for segment in parsed.query.split("&"):
            if not segment:
                continue
            pieces = segment.split("=", 1)
            pairs.append((pieces[0], pieces[1] if len(pieces) > 1 else ""))
        pairs.sort(key=lambda kv: kv[0])
        canonical_query = "&".join(f"{k}={v}" for k, v in pairs)
        canonical_url = f"{path}?{canonical_query}"
    else:
        canonical_url = path

    body_bytes = body.encode("utf-8") if body is not None else None
    if body_bytes:
        body_length = str(len(body_bytes))
        body_hash = md5_hex(body_bytes[:102400])
    else:
        body_length = ""
        body_hash = ""

    return "\n".join(
        [
            method.upper(),
            accept or "",
            content_type or "",
            body_length,
            str(timestamp),
            body_hash,
            canonical_url,
        ]
    )

def generate_x_tr_signature(method: str, accept: str | None, content_type: str | None, url: str, body: str | None, timestamp: int, use_alt_key: bool = False) -> str:
    canonical = build_canonical_string(method, accept, content_type, url, body, timestamp)
    key = get_secret_bytes(use_alt_key)
    digest = hmac.new(key, canonical.encode("utf-8"), hashlib.md5).digest()
    sig_b64 = base64.b64encode(digest).decode("ascii")
    return f"{timestamp}|2|{sig_b64}"

def build_auth_headers(method: str, url: str, body: str | None = None, token: str | None = None, device_id: str | None = None, use_alt_key: bool = False, content_type: str = "application/json", accept: str = "application/json") -> Dict[str, str]:
    ts = int(time.time() * 1000)
    dev_id = device_id or generate_device_id()
    headers = {
        "user-agent": MODERN_USER_AGENT,
        "accept": accept,
        "content-type": content_type,
        "connection": "keep-alive",
        "x-client-token": generate_x_client_token(ts),
        "x-tr-signature": generate_x_tr_signature(method, accept, content_type, url, body, ts, use_alt_key),
        "x-client-info": generate_client_info(dev_id),
        "x-client-status": "0",
    }
    if token:
        headers["authorization"] = f"Bearer {token}"
    return headers

def extract_policy_resource(sign_cookie: str | None) -> str | None:
    if not sign_cookie:
        return None
    m_edge = re.search(r"Edge-Cache-Cookie=urlprefix=([^:;\s]+)", sign_cookie)
    if m_edge:
        try:
            decoded = _b64decode(m_edge.group(1)).decode("utf-8").rstrip("/")
            return decoded + "/index.mpd"
        except Exception:
            pass
    m_cf = re.search(r"CloudFront-Policy=([^;]+)", sign_cookie)
    if m_cf:
        raw = m_cf.group(1)
        for t in ("cf", "std"):
            try:
                b = raw.replace("-", "+").replace("_", "=") if t == "cf" else raw
                b += "=" * (-len(b) % 4)
                data = json.loads(base64.b64decode(b).decode("utf-8"))
                for s in data.get("Statement", []):
                    res = s.get("Resource")
                    if res:
                        return res.rstrip("*").rstrip("/") + "/index.mpd"
            except Exception:
                pass
    return None

def _int_env(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _upstream_timeout() -> int:
    return _int_env("MOVIEBOX_UPSTREAM_TIMEOUT", default=20, minimum=3, maximum=45)


def _web_domain_timeout() -> int:
    return _int_env("MOVIEBOX_WEB_DOMAIN_TIMEOUT", default=5, minimum=1, maximum=15)


def _web_stream_budget() -> int:
    return _int_env("MOVIEBOX_WEB_STREAM_BUDGET_SEC", default=16, minimum=2, maximum=45)


class MovieBoxEngine:
    _instance: Optional["MovieBoxEngine"] = None
    _instance_lock = threading.Lock()

    def __init__(self):
        self.device_id = generate_device_id()
        self.bearer_token: Optional[str] = None
        # Optional egress proxy (MOVIEBOX_PROXY_URL); applies to all upstream requests via this session only.
        self.proxy_url = proxy_config.get_proxy_url()
        self._token_lock = threading.Lock()
        self._thread_local = threading.local()
        self.http_backend = "curl_cffi" if cr else "httpx"

    def _create_session(self):
        timeout = _upstream_timeout()
        if cr:
            try:
                client = cr.Session(impersonate="chrome120", **proxy_config.curl_cffi_kwargs(self.proxy_url))
                self.http_backend = "curl_cffi"
                return client
            except Exception as exc:
                logger.warning("curl_cffi session init failed (%s); falling back to httpx", type(exc).__name__)
        self.http_backend = "httpx"
        return httpx.Client(timeout=timeout, follow_redirects=True, **proxy_config.httpx_kwargs(self.proxy_url))

    @property
    def session(self):
        client = getattr(self._thread_local, "session", None)
        if client is None:
            client = self._create_session()
            self._thread_local.session = client
        return client

    @session.setter
    def session(self, value) -> None:
        self._thread_local.session = value

    def reset_session(self) -> None:
        client = getattr(self._thread_local, "session", None)
        self._thread_local.session = None
        if client is not None and hasattr(client, "close"):
            try:
                client.close()
            except Exception:
                pass

    @classmethod
    def reset_instance(cls) -> None:
        with cls._instance_lock:
            if cls._instance is not None:
                cls._instance.reset_session()
            cls._instance = None

    @classmethod
    def get_instance(cls) -> "MovieBoxEngine":
        desired_proxy = proxy_config.get_proxy_url()
        with cls._instance_lock:
            if cls._instance is None or cls._instance.proxy_url != desired_proxy:
                cls._instance = MovieBoxEngine()
            return cls._instance

    def bootstrap_token(self, force: bool = False, stale_token: Optional[str] = None) -> str:
        with self._token_lock:
            if self.bearer_token and not force:
                return self.bearer_token
            if force and stale_token and self.bearer_token and self.bearer_token != stale_token:
                return self.bearer_token

            headers = build_auth_headers("GET", BOOTSTRAP_URL, device_id=self.device_id)
            timeout = _upstream_timeout()
            resp = None
            last_exc: Optional[Exception] = None
            for attempt in range(2):
                try:
                    resp = self.session.get(BOOTSTRAP_URL, headers=headers, timeout=timeout)
                    break
                except Exception as exc:
                    last_exc = exc
                    logger.warning("bootstrap_token transport error (attempt=%d): %s", attempt + 1, type(exc).__name__)
                    self.reset_session()
            if resp is None:
                raise HTTPException(status_code=502, detail=f"Failed to connect for MovieBox token ({type(last_exc).__name__})")

            x_user = resp.headers.get("x-user")
            if not x_user:
                raise HTTPException(status_code=502, detail="Failed to bootstrap MovieBox token")
            try:
                token_data = json.loads(x_user)
            except Exception:
                raise HTTPException(status_code=502, detail="Invalid token payload in upstream header")
            token = token_data.get("token")
            if not token:
                raise HTTPException(status_code=502, detail="Empty token in upstream header")
            self.bearer_token = token
            return token

    def api_request(self, method: str, path_or_url: str, body_dict: Optional[Dict[str, Any]] = None, use_token: bool = True, retry_auth: bool = True) -> Dict[str, Any]:
        if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
            full_url = path_or_url
        else:
            full_url = f"{NATIVE_API_BASE}{path_or_url}"

        used_token: Optional[str] = None
        if use_token:
            used_token = self.bearer_token or self.bootstrap_token()

        body_str = json.dumps(body_dict, separators=(",", ":")) if body_dict is not None else None
        headers = build_auth_headers(
            method=method,
            url=full_url,
            body=body_str,
            token=used_token,
            device_id=self.device_id,
        )
        data_bytes = body_str.encode("utf-8") if body_str is not None else None
        timeout = _upstream_timeout()
        try:
            if method.upper() == "POST":
                resp = self.session.post(full_url, headers=headers, data=data_bytes, timeout=timeout)
            else:
                resp = self.session.get(full_url, headers=headers, timeout=timeout)
        except Exception as exc:
            logger.warning("api_request transport error (%s %s): %s", method.upper(), path_or_url, type(exc).__name__)
            self.reset_session()
            raise HTTPException(status_code=502, detail=f"Upstream request failed ({type(exc).__name__})")

        if resp.status_code in (401, 441) and retry_auth and use_token:
            self.bootstrap_token(force=True, stale_token=used_token)
            return self.api_request(method, path_or_url, body_dict, use_token, retry_auth=False)
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"API returned HTTP {resp.status_code}")
        return resp.json()

    def search(self, query: str, page: int = 1, per_page: int = 20) -> List[Dict[str, Any]]:
        payload = {"keyword": query, "page": page, "perPage": per_page}
        url = "/wefeed-mobile-bff/subject-api/search"
        data = self.api_request("POST", url, body_dict=payload).get("data", {})
        raw_items = data.get("items", []) or data.get("list", [])
        results = []
        for item in raw_items:
            sub = item.get("subject", item)
            results.append({
                "subject_id": str(sub.get("subjectId")),
                "title": sub.get("title"),
                "type": "Movie" if sub.get("subjectType") == 1 else "Series",
                "subject_type": sub.get("subjectType"),
                "release_date": sub.get("releaseDate"),
                "imdb_rating": sub.get("imdbRatingValue"),
                "genre": sub.get("genre"),
                "cover": sub.get("cover", {}).get("url") if isinstance(sub.get("cover"), dict) else None,
                "detail_path": sub.get("detailPath"),
                "language": sub.get("language")
            })
        return results

    def get_details(self, subject_id: str) -> Dict[str, Any]:
        url = f"/wefeed-mobile-bff/subject-api/get?subjectId={subject_id}"
        data = self.api_request("GET", url).get("data", {})
        detail_url_str = data.get("detailUrl", "")
        detail_path = detail_url_str.split("/")[-1] if "/" in detail_url_str else detail_url_str
        return {
            "subject_id": str(data.get("subjectId")),
            "title": data.get("title"),
            "subject_type": data.get("subjectType"),
            "type": "Movie" if data.get("subjectType") == 1 else "Series",
            "description": data.get("description"),
            "release_date": data.get("releaseDate"),
            "duration": data.get("duration"),
            "imdb_rating": data.get("imdbRatingValue"),
            "genre": data.get("genre"),
            "country": data.get("countryName"),
            "language": data.get("language"),
            "cover": data.get("cover", {}).get("url") if isinstance(data.get("cover"), dict) else None,
            "detail_path": detail_path,
            "dubs": [
                {
                    "subject_id": str(d.get("subjectId")),
                    "lang_name": d.get("lanName"),
                    "language": d.get("language"),
                }
                for d in data.get("dubs", [])
                if isinstance(d, dict)
            ]
        }

    def get_episodes(self, subject_id: str) -> List[Dict[str, Any]]:
        url = f"/wefeed-mobile-bff/subject-api/season-info?subjectId={subject_id}"
        res = self.api_request("GET", url)
        seasons = res.get("data", {}).get("seasons", [])
        season_list = []
        for s in seasons:
            season_list.append({
                "season": s.get("se", 1),
                "episode_count": s.get("maxEp", 1),
                "resolutions": s.get("resolutions", [])
            })
        return season_list

    def get_streams(self, subject_id: str, season: int = 0, episode: int = 0, detail_path: Optional[str] = None) -> List[Dict[str, Any]]:
        if not detail_path:
            try:
                details = self.get_details(subject_id)
                detail_path = details.get("detail_path", "")
            except Exception:
                detail_path = ""
        token = self.bootstrap_token()
        streams: List[Dict[str, Any]] = []
        seen_urls = set()
        domain_timeout = _web_domain_timeout()
        deadline = time.monotonic() + _web_stream_budget()

        for domain in WEB_DOMAINS:
            remaining = deadline - time.monotonic()
            if remaining <= 0.5:
                break
            play_url = (
                f"{domain}/wefeed-h5api-bff/subject/play?"
                f"subjectId={subject_id}&se={season}&ep={episode}&detailPath={detail_path}&"
                f"streamSignType=1&supportCodecs%5Bhevc%5D=1&supportCodecs%5Bh264%5D=1"
            )
            referer = f"{domain}/movies/{detail_path}?id={subject_id}&type=/movie/detail&detailSe=&detailEp=&lang=en"
            headers = {
                "User-Agent": WEB_USER_AGENT,
                "Referer": referer,
                "Accept": "application/json",
                "x-client-info": '{"timezone":"Asia/Calcutta"}',
                "x-request-lang": "en",
                "x-vip-restrict": "0",
                "x-no-high-risk-restrict": "0",
                "x-source": "moviebox",
                "Authorization": f"Bearer {token}",
            }
            try:
                resp = self.session.get(play_url, headers=headers, timeout=min(domain_timeout, remaining))
                if resp.status_code != 200:
                    continue
                data = resp.json().get("data", {})
                raw_streams = data.get("streams", [])
                dash_items = data.get("dash", [])

                if raw_streams or dash_items:
                    for st in raw_streams:
                        url = st.get("url")
                        if not url or url in seen_urls:
                            continue
                        seen_urls.add(url)
                        res_str = str(st.get("resolutions", "unknown"))
                        size_bytes = int(st.get("size") or 0)
                        size_mb = size_bytes / (1024 * 1024) if size_bytes else 0
                        quality_val = 0
                        for q in (2160, 1440, 1080, 720, 480, 360, 240):
                            if str(q) in res_str:
                                quality_val = q
                                break
                        streams.append({
                            "source": f"Web CDN ({domain})",
                            "format": st.get("format", "MP4"),
                            "quality": f"{quality_val}p" if quality_val else res_str,
                            "quality_value": quality_val,
                            "resolution_tag": res_str,
                            "url": url,
                            "size_mb": round(size_mb, 1),
                            "codec": st.get("codecName"),
                            "duration_sec": st.get("duration"),
                            "headers": {
                                "User-Agent": "Mozilla/5.0",
                                "Referer": f"{domain}/",
                                "Origin": domain,
                            }
                        })

                    for d in dash_items:
                        url = d.get("url")
                        cookie = d.get("signCookie")
                        extracted_mpd = extract_policy_resource(cookie) if cookie else None
                        final_url = extracted_mpd or url
                        if final_url and final_url not in seen_urls:
                            seen_urls.add(final_url)
                            res_tag = str(d.get("resolutions", "adaptive"))
                            streams.append({
                                "source": f"Web DASH ({domain})",
                                "format": "DASH",
                                "quality": "1080p (Adaptive)" if "1080" in res_tag else "Adaptive",
                                "quality_value": 1080 if "1080" in res_tag else 999,
                                "resolution_tag": res_tag,
                                "url": final_url,
                                "size_mb": 0,
                                "codec": "hevc/h264",
                                "duration_sec": None,
                                "cookie": cookie,
                                "headers": {
                                    "User-Agent": "Mozilla/5.0",
                                    "Referer": f"{domain}/",
                                    "Origin": domain,
                                }
                            })
                    break
            except Exception:
                continue

        try:
            native_url = f"/wefeed-mobile-bff/subject-api/play-info?subjectId={subject_id}&se={season}&ep={episode}"
            native_data = self.api_request("GET", native_url).get("data", {})
            for st in native_data.get("streams", []):
                raw_url = st.get("url")
                if not raw_url or "b164fbfb4347792950bdfbfb563d39d9" in raw_url:
                    continue
                cookie = st.get("signCookie")
                policy_url = extract_policy_resource(cookie) if cookie else None
                final_url = policy_url or raw_url
                if final_url in seen_urls:
                    continue
                seen_urls.add(final_url)
                res_str = str(st.get("resolutions", ""))
                quality_val = 0
                for q in (2160, 1440, 1080, 720, 480, 360, 240):
                    if str(q) in res_str:
                        quality_val = q
                        break
                size_bytes = int(st.get("size") or 0)
                size_mb = size_bytes / (1024 * 1024) if size_bytes else 0
                streams.append({
                    "source": "Mobile Native CDN",
                    "format": "DASH" if (policy_url or ".mpd" in final_url) else st.get("format", "MP4"),
                    "quality": f"{quality_val}p" if quality_val else (res_str or "Default"),
                    "quality_value": quality_val,
                    "resolution_tag": res_str,
                    "url": final_url,
                    "size_mb": round(size_mb, 1),
                    "codec": st.get("codecName"),
                    "duration_sec": st.get("duration"),
                    "headers": {
                        "User-Agent": MODERN_USER_AGENT,
                        "Referer": "https://api3.aoneroom.com/",
                    }
                })
        except Exception:
            pass

        streams.sort(key=lambda s: s["quality_value"], reverse=True)
        return streams

    def get_subtitles(self, subject_id: str, stream_id: Optional[str] = None, season: int = 0, episode: int = 0) -> List[Dict[str, Any]]:
        subs: List[Dict[str, Any]] = []
        seen_urls = set()

        if not stream_id:
            try:
                native_url = f"/wefeed-mobile-bff/subject-api/play-info?subjectId={subject_id}&se={season}&ep={episode}"
                raw_streams = self.api_request("GET", native_url).get("data", {}).get("streams", [])
                if raw_streams and raw_streams[0].get("id"):
                    stream_id = str(raw_streams[0]["id"])
            except Exception:
                pass

        def _add_sub(item: Dict[str, Any]):
            u = item.get("url")
            if u and u not in seen_urls:
                seen_urls.add(u)
                subs.append({
                    "id": str(item.get("id", "")),
                    "language": item.get("lanName") or item.get("language") or "English",
                    "code": item.get("lan", ""),
                    "url": u,
                    "size": item.get("size")
                })

        if stream_id:
            try:
                url = f"/wefeed-mobile-bff/subject-api/get-stream-captions?subjectId={subject_id}&streamId={stream_id}"
                data = self.api_request("GET", url).get("data", {})
                captions = data if isinstance(data, list) else data.get("extCaptions") or data.get("captions") or []
                for s in captions:
                    if isinstance(s, dict):
                        _add_sub(s)
            except Exception:
                pass

        try:
            res_id = stream_id or "0"
            url = f"/wefeed-mobile-bff/subject-api/get-ext-captions?subjectId={subject_id}&resourceId={res_id}&episode={episode}"
            data = self.api_request("GET", url).get("data", {})
            ext = data if isinstance(data, list) else data.get("extCaptions") or data.get("captions") or []
            for s in ext:
                if isinstance(s, dict):
                    _add_sub(s)
        except Exception:
            pass

        return subs

_DEFAULT_ENGINE = MovieBoxEngine.get_instance()
engine = _DEFAULT_ENGINE


def _get_engine() -> MovieBoxEngine:
    if engine is not _DEFAULT_ENGINE:
        return engine
    return MovieBoxEngine.get_instance()

@app.get("/", response_class=HTMLResponse, dependencies=[Depends(security.require_api_auth)])
async def dashboard():
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MovieBox API</title>
    <style>
        :root {
            --bg: #09090b;
            --surface: #121215;
            --surface-hover: #18181b;
            --border: #27272a;
            --text: #fafafa;
            --text-dim: #71717a;
            --accent: #3b82f6;
            --accent-soft: rgba(59, 130, 246, 0.12);
            --green: #10b981;
            --green-soft: rgba(16, 185, 129, 0.12);
            --radius: 8px;
            --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            background: var(--bg);
            color: var(--text);
            font-family: var(--sans);
            font-size: 14px;
            line-height: 1.5;
            padding: 32px 20px;
        }
        .wrap {
            max-width: 980px;
            margin: 0 auto;
            display: flex;
            flex-direction: column;
            gap: 28px;
        }
        header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 20px;
            border-bottom: 1px solid var(--border);
        }
        .brand {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .brand h1 {
            font-size: 18px;
            font-weight: 600;
            letter-spacing: -0.3px;
        }
        .pill {
            font-size: 11px;
            font-family: var(--mono);
            padding: 2px 7px;
            border-radius: 4px;
            background: var(--border);
            color: var(--text-dim);
        }
        .pill.active {
            background: var(--green-soft);
            color: var(--green);
        }
        .section-title {
            font-size: 13px;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            color: var(--text-dim);
            margin-bottom: 12px;
            font-weight: 600;
        }
        .box {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: var(--radius);
            padding: 18px;
        }
        .search-bar {
            display: flex;
            gap: 8px;
            position: relative;
        }
        .input-text {
            flex: 1;
            background: var(--bg);
            border: 1px solid var(--border);
            color: var(--text);
            padding: 10px 14px;
            border-radius: var(--radius);
            font-size: 14px;
            font-family: inherit;
            outline: none;
        }
        .input-text:focus {
            border-color: var(--accent);
        }
        .input-num {
            width: 80px;
            background: var(--bg);
            border: 1px solid var(--border);
            color: var(--text);
            padding: 10px 12px;
            border-radius: var(--radius);
            font-size: 14px;
            outline: none;
        }
        .btn-action {
            background: var(--text);
            color: var(--bg);
            border: none;
            padding: 10px 18px;
            border-radius: var(--radius);
            font-size: 13px;
            font-weight: 600;
            cursor: pointer;
            white-space: nowrap;
        }
        .btn-action:hover {
            opacity: 0.9;
        }
        .btn-ghost {
            background: transparent;
            color: var(--text);
            border: 1px solid var(--border);
            padding: 6px 12px;
            border-radius: 6px;
            font-size: 12px;
            font-weight: 500;
            cursor: pointer;
            text-decoration: none;
            display: inline-flex;
            align-items: center;
        }
        .btn-ghost:hover {
            background: var(--surface-hover);
        }
        .dropdown {
            position: absolute;
            top: 100%;
            left: 0;
            right: 0;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: var(--radius);
            margin-top: 4px;
            max-height: 240px;
            overflow-y: auto;
            z-index: 50;
            display: none;
        }
        .dropdown-item {
            padding: 10px 14px;
            cursor: pointer;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid #1c1c20;
        }
        .dropdown-item:hover {
            background: var(--surface-hover);
        }
        .media-row {
            display: flex;
            gap: 14px;
            align-items: center;
            margin-top: 16px;
            padding-top: 16px;
            border-top: 1px solid var(--border);
        }
        .media-poster {
            width: 44px;
            height: 62px;
            border-radius: 4px;
            object-fit: cover;
            background: var(--border);
        }
        .stream-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 12px 14px;
            border-bottom: 1px solid var(--border);
            font-size: 13px;
        }
        .stream-row:last-child {
            border-bottom: none;
        }
        .stream-spec {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .stream-badge {
            font-family: var(--mono);
            font-weight: 600;
            font-size: 11px;
            padding: 2px 6px;
            border-radius: 4px;
            background: var(--accent-soft);
            color: var(--accent);
        }
        .stream-badge.hd {
            background: var(--green-soft);
            color: var(--green);
        }
        .video-box {
            display: none;
            flex-direction: column;
            gap: 10px;
            margin-top: 16px;
        }
        video {
            width: 100%;
            max-height: 480px;
            background: #000;
            border-radius: var(--radius);
            border: 1px solid var(--border);
        }
        .endpoint-table {
            width: 100%;
            border-collapse: collapse;
        }
        .endpoint-table th, .endpoint-table td {
            padding: 12px 14px;
            text-align: left;
            border-bottom: 1px solid var(--border);
            font-size: 13px;
        }
        .endpoint-table tr:last-child td {
            border-bottom: none;
        }
        .endpoint-method {
            font-family: var(--mono);
            font-size: 11px;
            font-weight: 700;
            color: var(--accent);
        }
        .endpoint-path {
            font-family: var(--mono);
            color: var(--text);
        }
    </style>
</head>
<body>
    <div class="wrap">
        <header>
            <div class="brand">
                <h1>MovieBox API</h1>
                <span class="pill">v2.5.0</span>
                <span class="pill active">1080p Online</span>
            </div>
            <div>
                __DOCS_BUTTON__
            </div>
        </header>

        <div>
            <div class="section-title">Stream & Subtitle Resolver</div>
            <div class="box">
                <div class="search-bar">
                    <input type="text" id="searchInput" class="input-text" placeholder="Search title or paste Subject ID (e.g. Avatar, 8906247916759695608)..." autocomplete="off">
                    <input type="number" id="seasonInput" class="input-num" placeholder="S" title="Season" value="0">
                    <input type="number" id="episodeInput" class="input-num" placeholder="E" title="Episode" value="0">
                    <button class="btn-action" onclick="resolveStreams()">Resolve</button>
                    <div id="dropdownList" class="dropdown"></div>
                </div>

                <div id="mediaHeader" style="display: none;" class="media-row">
                    <img id="mediaPoster" class="media-poster">
                    <div>
                        <div id="mediaTitle" style="font-weight: 600; font-size: 15px;"></div>
                        <div id="mediaMeta" style="font-size: 12px; color: var(--text-dim); margin-top: 2px;"></div>
                    </div>
                </div>

                <div class="video-box" id="playerContainer">
                    <video id="player" controls playsinline></video>
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span id="playerStatus" style="font-size: 12px; color: var(--text-dim); font-family: var(--mono);"></span>
                        <select id="subPicker" onchange="switchSubtitle(this.value)" class="input-text" style="max-width: 220px; padding: 6px 10px; font-size: 12px;">
                            <option value="">Subtitles Off</option>
                        </select>
                    </div>
                </div>

                <div id="streamList" style="margin-top: 14px;"></div>
            </div>
        </div>

        <div>
            <div class="section-title">Endpoints (Click Test to Open Raw JSON)</div>
            <div class="box" style="padding: 0;">
                <table class="endpoint-table">
                    <thead>
                        <tr style="color: var(--text-dim); font-size: 11px; text-transform: uppercase;">
                            <th style="width: 70px;">Method</th>
                            <th>Endpoint Path</th>
                            <th>Description</th>
                            <th style="width: 110px; text-align: right;">Action</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path"><span class="pill" style="margin-right: 6px;">Movie</span>/api/stream/8906247916759695608</td>
                            <td style="color: var(--text-dim);">Movie Streams 1080p, 720p, 480p (Avatar)</td>
                            <td style="text-align: right;"><a href="/api/stream/8906247916759695608" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path"><span class="pill" style="margin-right: 6px;">Movie</span>/api/stream/8906247916759695608/captions</td>
                            <td style="color: var(--text-dim);">Movie Subtitle Tracks .srt (Avatar)</td>
                            <td style="text-align: right;"><a href="/api/stream/8906247916759695608/captions" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path"><span class="pill active" style="margin-right: 6px;">Series</span>/episodes/6207982430134357800</td>
                            <td style="color: var(--text-dim);">TV Seasons & Episode Counts (Breaking Bad)</td>
                            <td style="text-align: right;"><a href="/episodes/6207982430134357800" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path"><span class="pill active" style="margin-right: 6px;">Series</span>/api/stream/6207982430134357800?se=1&ep=1</td>
                            <td style="color: var(--text-dim);">TV Episode Stream: Season 1, Episode 1</td>
                            <td style="text-align: right;"><a href="/api/stream/6207982430134357800?se=1&ep=1" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path"><span class="pill active" style="margin-right: 6px;">Series</span>/api/stream/6207982430134357800?se=1&ep=2</td>
                            <td style="color: var(--text-dim);">TV Episode Stream: Season 1, Episode 2</td>
                            <td style="text-align: right;"><a href="/api/stream/6207982430134357800?se=1&ep=2" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path"><span class="pill active" style="margin-right: 6px;">Series</span>/api/stream/6207982430134357800/captions?se=1&ep=1</td>
                            <td style="color: var(--text-dim);">TV Episode Subtitles: Season 1, Episode 1</td>
                            <td style="text-align: right;"><a href="/api/stream/6207982430134357800/captions?se=1&ep=1" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path">/search?q=Avatar</td>
                            <td style="color: var(--text-dim);">Search catalog with metadata & IDs</td>
                            <td style="text-align: right;"><a href="/search?q=Avatar" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path">/search/suggest?q=Avatar</td>
                            <td style="color: var(--text-dim);">Real-time search autocomplete suggestions</td>
                            <td style="text-align: right;"><a href="/search/suggest?q=Avatar" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path">/detail/8906247916759695608</td>
                            <td style="color: var(--text-dim);">Deep metadata, audio dubs, and plot summary</td>
                            <td style="text-align: right;"><a href="/detail/8906247916759695608" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path">/movies?page=1</td>
                            <td style="color: var(--text-dim);">Paginated movie feed</td>
                            <td style="text-align: right;"><a href="/movies?page=1" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path">/tv-series?page=1</td>
                            <td style="color: var(--text-dim);">Paginated TV series feed</td>
                            <td style="text-align: right;"><a href="/tv-series?page=1" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path">/home</td>
                            <td style="color: var(--text-dim);">Banners, hot sections, and operating feeds</td>
                            <td style="text-align: right;"><a href="/home" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                    </tbody>
                </table>
            </div>
        </div>
    </div>

    <script>
        let searchTimer = null;
        let activeSubjectId = "";
        const searchInput = document.getElementById("searchInput");
        const dropdownList = document.getElementById("dropdownList");

        searchInput.addEventListener("input", (e) => {
            clearTimeout(searchTimer);
            const val = e.target.value.trim();
            if (val.length < 2) {
                dropdownList.style.display = "none";
                return;
            }
            if (/^\\d{15,}$/.test(val)) {
                activeSubjectId = val;
                dropdownList.style.display = "none";
                return;
            }
            searchTimer = setTimeout(async () => {
                try {
                    const res = await fetch(`/search/suggest?q=${encodeURIComponent(val)}`);
                    const data = await res.json();
                    const list = data.suggestions || [];
                    if (!list.length) {
                        dropdownList.style.display = "none";
                        return;
                    }
                    dropdownList.innerHTML = list.map(item => `
                        <div class="dropdown-item" onclick="selectItem('${item.subject_id}', '${item.title.replace(/'/g, "\\\\'")}')">
                            <span style="font-weight: 500;">${item.title}</span>
                            <span style="font-family: var(--mono); font-size: 11px; color: var(--text-dim);">${item.subject_id}</span>
                        </div>
                    `).join("");
                    dropdownList.style.display = "block";
                } catch (err) {}
            }, 200);
        });

        function selectItem(id, title) {
            activeSubjectId = id;
            searchInput.value = title;
            dropdownList.style.display = "none";
            resolveStreams();
        }

        async function resolveStreams() {
            const val = searchInput.value.trim();
            const subjectId = /^\\d{15,}$/.test(val) ? val : (activeSubjectId || val);
            const se = parseInt(document.getElementById("seasonInput").value) || 0;
            const ep = parseInt(document.getElementById("episodeInput").value) || 0;

            if (!subjectId) {
                alert("Please enter a title or Subject ID");
                return;
            }

            const streamList = document.getElementById("streamList");
            streamList.innerHTML = '<div style="padding: 12px; color: var(--text-dim); font-size: 13px;">Resolving streams...</div>';

            try {
                const [streamRes, capRes, detailRes] = await Promise.all([
                    fetch(`/api/stream/${subjectId}?se=${se}&ep=${ep}`).then(r => r.json()),
                    fetch(`/api/stream/${subjectId}/captions?se=${se}&ep=${ep}`).then(r => r.json()),
                    fetch(`/detail/${subjectId}`).then(r => r.json()).catch(() => null)
                ]);

                if (detailRes && detailRes.title) {
                    document.getElementById("mediaHeader").style.display = "flex";
                    document.getElementById("mediaTitle").textContent = `${detailRes.title} (${detailRes.type})`;
                    document.getElementById("mediaMeta").textContent = `${detailRes.release_date || ""} • IMDb: ${detailRes.imdb_rating || "N/A"} • ${detailRes.genre || ""}`;
                    if (detailRes.cover) {
                        const p = document.getElementById("mediaPoster");
                        p.src = detailRes.cover;
                        p.style.display = "block";
                    }
                }

                const streams = streamRes.streams || [];
                if (!streams.length) {
                    streamList.innerHTML = '<div style="padding: 12px; color: var(--text-dim); font-size: 13px;">No streams found for this request.</div>';
                    return;
                }

                streamList.innerHTML = streams.map((s, idx) => `
                    <div class="stream-row">
                        <div class="stream-spec">
                            <span class="stream-badge ${s.quality.includes('1080') ? 'hd' : ''}">${s.quality}</span>
                            <span style="font-weight: 500;">${s.format}</span>
                            <span style="color: var(--text-dim); font-size: 12px;">${s.size_mb ? s.size_mb + ' MB' : 'DASH Master'}</span>
                            <span style="color: var(--text-dim); font-size: 12px;">${s.codec || ''}</span>
                        </div>
                        <div style="display: flex; gap: 6px;">
                            <button class="btn-ghost" onclick="play('${encodeURIComponent(JSON.stringify(s))}')">Play</button>
                            <a class="btn-ghost" href="${s.url}" target="_blank">Open Raw</a>
                            <button class="btn-ghost" onclick="copyUrl('${s.url}')">Copy</button>
                        </div>
                    </div>
                `).join("");

                const subs = capRes.captions || [];
                const subPicker = document.getElementById("subPicker");
                subPicker.innerHTML = '<option value="">Subtitles Off</option>' + subs.map(sub => `
                    <option value="${sub.url}">${sub.language}</option>
                `).join("");

            } catch (err) {
                streamList.innerHTML = `<div style="padding: 12px; color: #ef4444; font-size: 13px;">Failed: ${err.message}</div>`;
            }
        }

        function play(encoded) {
            const stream = JSON.parse(decodeURIComponent(encoded));
            const player = document.getElementById("player");
            const container = document.getElementById("playerContainer");
            container.style.display = "flex";
            document.getElementById("playerStatus").textContent = `Playing: ${stream.quality} ${stream.format}`;
            player.src = stream.url;
            player.play().catch(() => {});
        }

        function copyUrl(url) {
            navigator.clipboard.writeText(url).then(() => alert("Stream URL copied to clipboard!"));
        }

        function switchSubtitle(url) {
            const player = document.getElementById("player");
            player.querySelectorAll("track").forEach(t => t.remove());
            if (!url) return;
            const t = document.createElement("track");
            t.kind = "captions";
            t.label = "Selected";
            t.srclang = "en";
            t.src = url;
            t.default = true;
            player.appendChild(t);
        }
    </script>
</body>
</html>
"""
    docs_button = "" if _DISABLE_DOCS else '<a class="btn-ghost" href="/docs" target="_blank">Swagger Docs</a>'
    return HTMLResponse(content=html_content.replace("__DOCS_BUTTON__", docs_button))

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/diagnostics/egress", dependencies=[Depends(security.require_diagnostics_auth)])
def diagnostics_egress(probe: bool = False):
    """Disabled by default unless MOVIEBOX_ENABLE_DIAGNOSTICS=1 and valid token provided.
    Never exposes credentials."""
    current_engine = _get_engine()
    _ = current_engine.session
    info: Dict[str, Any] = {
        "proxy": proxy_config.redacted_description(current_engine.proxy_url),
        "http_client": current_engine.http_backend,
        "warm_token_cached": bool(current_engine.bearer_token),
    }
    if probe:
        try:
            info["egress_ip"] = current_engine.session.get("https://api.ipify.org?format=json", timeout=10).json().get("ip")
        except Exception as exc:
            info["probe_error"] = type(exc).__name__
    return info


@app.get("/search", dependencies=[Depends(security.require_api_auth)])
def search(
    q: str = Query(..., min_length=1, max_length=120),
    page: int = Query(1, ge=1, le=500),
    per_page: int = Query(20, ge=1, le=50),
):
    return {"query": q, "page": page, "results": _get_engine().search(q, page=page, per_page=per_page)}


@app.get("/search/suggest", dependencies=[Depends(security.require_api_auth)])
def search_suggest(q: str = Query(..., min_length=1, max_length=120)):
    url = f"{API_BASE}/subject/search-suggest"
    headers = {"User-Agent": WEB_USER_AGENT, "Referer": "https://moviebox.ph/"}
    current_engine = _get_engine()
    try:
        resp = current_engine.session.post(url, headers=headers, json={"keyword": q, "perPage": 10}, timeout=min(15, _upstream_timeout()))
        raw = resp.json().get("data", {}).get("items", [])
    except Exception as exc:
        logger.warning("search_suggest upstream failed: %s", type(exc).__name__)
        raw = []
    suggestions = []
    for item in raw:
        sub = item.get("subject") or {}
        suggestions.append({
            "title": sub.get("title") or item.get("word") or item.get("title"),
            "slug": sub.get("detailPath") or item.get("detailPath"),
            "subject_id": str(sub.get("subjectId") or item.get("subjectId"))
        })
    return {"suggestions": suggestions}


@app.get("/detail/{subject_id}", dependencies=[Depends(security.require_api_auth)])
def get_detail(subject_id: str):
    clean_id = security.validate_subject_id(subject_id)
    return _get_engine().get_details(clean_id)


@app.get("/episodes/{subject_id}", dependencies=[Depends(security.require_api_auth)])
def get_episodes(subject_id: str):
    clean_id = security.validate_subject_id(subject_id)
    return {"subject_id": clean_id, "seasons": _get_engine().get_episodes(clean_id)}


@app.get("/api/stream/{subject_id}", dependencies=[Depends(security.require_api_auth)])
def get_streams(
    subject_id: str,
    se: int = Query(0, ge=0, le=200),
    ep: int = Query(0, ge=0, le=2000),
    detail_path: Optional[str] = Query(None, max_length=256),
):
    clean_id = security.validate_subject_id(subject_id)
    streams = _get_engine().get_streams(clean_id, season=se, episode=ep, detail_path=detail_path)
    return {
        "subject_id": clean_id,
        "season": se,
        "episode": ep,
        "count": len(streams),
        "streams": streams
    }


@app.get("/api/stream/{subject_id}/captions", dependencies=[Depends(security.require_api_auth)])
def get_captions(
    subject_id: str,
    se: int = Query(0, ge=0, le=200),
    ep: int = Query(0, ge=0, le=2000),
    stream_id: Optional[str] = Query(None, max_length=64),
):
    clean_id = security.validate_subject_id(subject_id)
    subs = _get_engine().get_subtitles(clean_id, stream_id=stream_id, season=se, episode=ep)
    return {
        "subject_id": clean_id,
        "season": se,
        "episode": ep,
        "count": len(subs),
        "captions": subs
    }


_CATALOGUE_SORT_MAP = {
    "Hottest": "Hottest",
    "HOTTEST": "Hottest",
    "POPULAR": "Hottest",
    "Latest": "Latest",
    "LATEST": "Latest",
    "NEWEST": "Latest",
    "Rating": "Rating",
    "RATING": "Rating",
    "TOP_RATED": "Rating",
    "RANKING": "Rating",
    "ForYou": "ForYou",
    "FORYOU": "ForYou",
    "FOR_YOU": "ForYou",
    "RECOMMEND": "ForYou",
}

VERIFIED_CATALOGUE_GENRES = (
    "Action",
    "Adventure",
    "Animation",
    "Biography",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "History",
    "Horror",
    "Music",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Sport",
    "Thriller",
    "War",
    "Western",
)
_GENRE_ALLOWLIST_MAP = {g.lower(): g for g in VERIFIED_CATALOGUE_GENRES}

VERIFIED_CATALOGUE_COUNTRIES = (
    "United States",
    "India",
    "Korea",
    "United Kingdom",
    "Japan",
    "Nigeria",
)
_COUNTRY_ALLOWLIST_MAP = {
    **{c.lower(): c for c in VERIFIED_CATALOGUE_COUNTRIES},
    "south korea": "Korea",
}
_CLASSIFY_ALLOWLIST_MAP = {
    "hindi dub": "Hindi dub",
}
_VALID_SUBJECT_TYPES = {1, 2}
_EXCLUDED_HOME_OP_TYPES = {"SPORT_LIVE", "FILTER"}


def _normalize_optional_filter(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    clean = value.strip()
    if not clean or clean.lower() == "all":
        return None
    return clean


def _validate_sort(sort: Optional[str]) -> str:
    clean = _normalize_optional_filter(sort)
    if clean is None:
        return "ForYou"
    mapped = _CATALOGUE_SORT_MAP.get(clean) or _CATALOGUE_SORT_MAP.get(clean.upper())
    if not mapped:
        raise HTTPException(status_code=400, detail=f"Unsupported sort parameter: {clean}")
    return mapped


def _validate_genre(genre: Optional[str]) -> Optional[str]:
    clean = _normalize_optional_filter(genre)
    if clean is None:
        return None
    mapped = _GENRE_ALLOWLIST_MAP.get(clean.lower())
    if not mapped:
        raise HTTPException(status_code=400, detail=f"Unsupported genre filter: {clean}")
    return mapped


def _validate_country(country: Optional[str]) -> Optional[str]:
    clean = _normalize_optional_filter(country)
    if clean is None:
        return None
    mapped = _COUNTRY_ALLOWLIST_MAP.get(clean.lower())
    if not mapped:
        raise HTTPException(status_code=400, detail=f"Unsupported country filter: {clean}")
    return mapped


def _validate_year(year: Optional[str]) -> Optional[str]:
    clean = _normalize_optional_filter(year)
    if clean is None:
        return None
    if not re.fullmatch(r"\d{4}", clean):
        raise HTTPException(status_code=400, detail="year must be a 4-digit year (YYYY)")
    year_num = int(clean)
    if year_num < 1900 or year_num > 2100:
        raise HTTPException(status_code=400, detail="year is out of valid range (1900-2100)")
    return clean


def _validate_classify(classify: Optional[str]) -> Optional[str]:
    clean = _normalize_optional_filter(classify)
    if clean is None:
        return None
    mapped = _CLASSIFY_ALLOWLIST_MAP.get(clean.lower())
    if not mapped:
        raise HTTPException(status_code=400, detail=f"Unsupported classify filter: {clean}")
    return mapped


def _coerce_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def _matches_home_kind(subject_type: Optional[int], kind: Optional[str]) -> bool:
    if subject_type not in _VALID_SUBJECT_TYPES:
        return False
    if kind == "movie":
        return subject_type == 1
    if kind == "tv":
        return subject_type == 2
    return True


def _filter_home_payload(raw_payload: Dict[str, Any], kind: Optional[str] = None) -> Dict[str, Any]:
    data = raw_payload.get("data")
    if not isinstance(data, dict):
        return raw_payload

    operating_list = data.get("operatingList")
    if not isinstance(operating_list, list):
        return raw_payload

    filtered_ops: List[Dict[str, Any]] = []
    for op in operating_list:
        if not isinstance(op, dict):
            continue
        op_type = str(op.get("type") or "").strip().upper()
        if op_type in _EXCLUDED_HOME_OP_TYPES or (op_type != "BANNER" and "filters" in op and not op.get("subjects")):
            continue

        if op_type == "BANNER" or isinstance(op.get("banner"), dict):
            banner_obj = op.get("banner")
            if not isinstance(banner_obj, dict):
                continue
            raw_items = banner_obj.get("items") or []
            kept_banner_items = []
            for entry in raw_items:
                if not isinstance(entry, dict):
                    continue
                sub = entry.get("subject") if isinstance(entry.get("subject"), dict) else None
                src = sub or entry
                sid_raw = src.get("subjectId") if src.get("subjectId") is not None else entry.get("subjectId")
                sid_str = str(sid_raw).strip() if sid_raw is not None else ""
                stype = _coerce_int(src.get("subjectType") if src.get("subjectType") is not None else entry.get("subjectType"))
                external_url = str(entry.get("url") or "").strip()
                if not sid_str or sid_str == "0" or external_url:
                    continue
                if not _matches_home_kind(stype, kind):
                    continue
                kept_banner_items.append(entry)

            if kept_banner_items:
                updated_op = dict(op)
                updated_banner = dict(banner_obj)
                updated_banner["items"] = kept_banner_items
                updated_op["banner"] = updated_banner
                updated_op["section_kind"] = "banner"
                filtered_ops.append(updated_op)
            continue

        raw_subjects = op.get("subjects")
        if not isinstance(raw_subjects, list) or not raw_subjects:
            continue

        kept_subjects = []
        for sub in raw_subjects:
            if not isinstance(sub, dict):
                continue
            sid_raw = sub.get("subjectId") or sub.get("subject_id")
            sid_str = str(sid_raw).strip() if sid_raw is not None else ""
            stype = _coerce_int(sub.get("subjectType"))
            if not sid_str or sid_str == "0":
                continue
            if not _matches_home_kind(stype, kind):
                continue
            kept_subjects.append(sub)

        if not kept_subjects:
            continue

        updated_op = dict(op)
        updated_op["subjects"] = kept_subjects
        updated_op["section_kind"] = "upcoming" if op_type == "APPOINTMENT_LIST" else "rail"
        filtered_ops.append(updated_op)

    updated_data = dict(data)
    updated_data["operatingList"] = filtered_ops
    updated_data["genres"] = list(VERIFIED_CATALOGUE_GENRES)
    result = dict(raw_payload)
    result["data"] = updated_data
    return result


def _fetch_filter_catalogue(
    channel_id: int,
    page: int,
    per_page: int,
    sort: Optional[str] = "ForYou",
    genre: Optional[str] = None,
    country: Optional[str] = None,
    year: Optional[str] = None,
    classify: Optional[str] = None,
) -> Dict[str, Any]:
    validated_sort = _validate_sort(sort)
    validated_genre = _validate_genre(genre)
    validated_country = _validate_country(country)
    validated_year = _validate_year(year)
    validated_classify = _validate_classify(classify)

    # Upstream subject/filter returns 0 items for genre="Western" combined with sort="Hottest" (M0 probe).
    if validated_genre == "Western" and validated_sort == "Hottest":
        validated_sort = "ForYou"

    url = f"{API_BASE}/subject/filter"
    payload: Dict[str, Any] = {
        "channelId": channel_id,
        "sort": validated_sort,
        "page": page,
        "perPage": per_page,
    }
    if validated_genre:
        payload["genre"] = validated_genre
    if validated_country:
        payload["country"] = validated_country
    if validated_year:
        payload["year"] = validated_year
    if validated_classify:
        payload["classify"] = validated_classify

    current_engine = _get_engine()
    try:
        resp = current_engine.session.post(
            url,
            headers={"User-Agent": WEB_USER_AGENT, "Referer": "https://moviebox.ph/"},
            json=payload,
            timeout=_upstream_timeout(),
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Upstream filter returned HTTP {resp.status_code}")
        data = resp.json().get("data", {})
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("catalogue upstream error (channel=%s): %s", channel_id, type(exc).__name__)
        raise HTTPException(status_code=502, detail="Failed to fetch catalogue from upstream")

    raw = data.get("items") or data.get("subjects") or []
    return {
        "page": page,
        "per_page": per_page,
        "total": data.get("pager", {}).get("totalCount") or len(raw),
        "filters_applied": {
            "channel_id": channel_id,
            "sort": validated_sort,
            "genre": validated_genre,
            "country": validated_country,
            "year": validated_year,
            "classify": validated_classify,
        },
        "items": [
            {
                "title": s.get("title"),
                "subject_id": str(s.get("subjectId")),
                "subject_type": s.get("subjectType"),
                "detail_path": s.get("detailPath"),
                "cover": s.get("cover", {}).get("url") if isinstance(s.get("cover"), dict) else None,
                "cover_width": s.get("cover", {}).get("width") if isinstance(s.get("cover"), dict) else None,
                "cover_height": s.get("cover", {}).get("height") if isinstance(s.get("cover"), dict) else None,
                "rating": s.get("imdbRatingValue"),
                "year": s.get("releaseDate", "")[:4] if s.get("releaseDate") else None,
                "genre": s.get("genre"),
                "country": s.get("countryName"),
            }
            for s in raw
        ]
    }


@app.get("/movies", dependencies=[Depends(security.require_api_auth)])
def get_movies(
    page: int = Query(1, ge=1, le=500),
    per_page: int = Query(24, ge=1, le=50),
    sort: str = Query("ForYou", max_length=32),
    genre: Optional[str] = Query(None, max_length=64),
    country: Optional[str] = Query(None, max_length=64),
    year: Optional[str] = Query(None, max_length=16),
    classify: Optional[str] = Query(None, max_length=32),
):
    return _fetch_filter_catalogue(
        channel_id=1,
        page=page,
        per_page=per_page,
        sort=sort,
        genre=genre,
        country=country,
        year=year,
        classify=classify,
    )


@app.get("/tv-series", dependencies=[Depends(security.require_api_auth)])
def get_tv_series(
    page: int = Query(1, ge=1, le=500),
    per_page: int = Query(24, ge=1, le=50),
    sort: str = Query("ForYou", max_length=32),
    genre: Optional[str] = Query(None, max_length=64),
    country: Optional[str] = Query(None, max_length=64),
    year: Optional[str] = Query(None, max_length=16),
    classify: Optional[str] = Query(None, max_length=32),
):
    return _fetch_filter_catalogue(
        channel_id=2,
        page=page,
        per_page=per_page,
        sort=sort,
        genre=genre,
        country=country,
        year=year,
        classify=classify,
    )


@app.get("/home", dependencies=[Depends(security.require_api_auth)])
def get_home(kind: Optional[str] = Query(None, max_length=16)):
    normalized_kind: Optional[str] = None
    if kind is not None and kind.strip():
        clean_kind = kind.strip().lower()
        if clean_kind not in ("movie", "tv"):
            raise HTTPException(status_code=400, detail="kind must be 'movie' or 'tv'")
        normalized_kind = clean_kind

    url = f"{API_BASE}/home?host=moviebox.ph"
    current_engine = _get_engine()
    try:
        resp = current_engine.session.get(
            url,
            headers={"User-Agent": WEB_USER_AGENT, "Referer": "https://moviebox.ph/"},
            timeout=_upstream_timeout(),
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Upstream home returned HTTP {resp.status_code}")
        return _filter_home_payload(resp.json(), kind=normalized_kind)
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("home upstream error: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="Failed to fetch home feed from upstream")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
