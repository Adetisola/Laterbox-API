"""Deterministic, local-only signed-stream expiry detection.

No network access. Never logs or returns signed material; only timestamps.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlsplit

MAX_STREAM_CACHE_TTL_SEC = 900.0
_DEFAULT_SAFETY_MARGIN_SEC = 30.0

_URL_EXPIRY_KEYS = ("exp", "expires", "t")
_COOKIE_EXPIRY_RE = re.compile(r"(?:^|[;:&,\s])(?:exp|expires|cloudfront-expires)=(\d{9,14})(?![\d])", re.IGNORECASE)
_JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*")
_POLICY_RE = re.compile(r"CloudFront-Policy=([^;\s]+)", re.IGNORECASE)


def safety_margin_sec() -> float:
    raw = os.environ.get("MOVIEBOX_STREAM_EXPIRY_MARGIN_SEC", "").strip()
    try:
        val = float(raw) if raw else _DEFAULT_SAFETY_MARGIN_SEC
    except ValueError:
        val = _DEFAULT_SAFETY_MARGIN_SEC
    return max(0.0, min(300.0, val))


def normalize_epoch(value: Any) -> Optional[float]:
    """Return epoch seconds for a plausible seconds/milliseconds timestamp, else None."""
    try:
        num = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    if num >= 1e11:  # milliseconds (1e11 s would be year 5138)
        num /= 1000.0
    if not (1e9 <= num < 1e11):
        return None
    return num


def _b64json(segment: str) -> Optional[Dict[str, Any]]:
    try:
        pad = segment + "=" * (-len(segment) % 4)
        data = json.loads(base64.urlsafe_b64decode(pad.encode()).decode("utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _jwt_expiries(text: str) -> List[float]:
    out: List[float] = []
    for tok in _JWT_RE.findall(text or ""):
        claims = _b64json(tok.split(".")[1])
        if claims and "exp" in claims:
            ts = normalize_epoch(claims["exp"])
            if ts is not None:
                out.append(ts)
    return out


def _policy_expiries(cookie: str) -> List[float]:
    out: List[float] = []
    m = _POLICY_RE.search(cookie or "")
    if not m:
        return out
    raw = m.group(1).replace("-", "+").replace("_", "=").replace("~", "/")
    try:
        data = json.loads(base64.b64decode(raw + "=" * (-len(raw) % 4)).decode("utf-8"))
        for stmt in data.get("Statement", []) if isinstance(data, dict) else []:
            ts = normalize_epoch(stmt["Condition"]["DateLessThan"]["AWS:EpochTime"])
            if ts is not None:
                out.append(ts)
    except Exception:
        pass
    return out


def _cookie_text(st: Dict[str, Any]) -> str:
    parts: List[str] = []
    for key in ("cookie", "signCookie", "sign_cookie"):
        if st.get(key):
            parts.append(str(st[key]))
    headers = st.get("headers")
    if isinstance(headers, dict):
        for hk, hv in headers.items():
            if str(hk).lower() == "cookie" and hv:
                parts.append(str(hv))
    return "; ".join(parts)


def stream_expiry(st: Dict[str, Any]) -> Tuple[Optional[float], Optional[str]]:
    """Earliest detectable absolute expiry (epoch seconds) of one stream and its kind.

    kind is one of "url", "cookie", "token" or None when nothing is detectable.
    """
    found: List[Tuple[float, str]] = []
    url = str(st.get("url") or "")
    if url:
        try:
            qs = {k.lower(): v for k, v in parse_qs(urlsplit(url).query).items()}
        except Exception:
            qs = {}
        for key in _URL_EXPIRY_KEYS:
            for val in qs.get(key, [])[:1]:
                ts = normalize_epoch(val)
                # "t" is commonly an *issue* time; only a future "t" can be an expiry.
                if key == "t" and ts is not None and ts <= time.time():
                    continue
                if ts is not None:
                    found.append((ts, "url"))
        found.extend((ts, "token") for ts in _jwt_expiries(unquote(url)))
    cookie = unquote(_cookie_text(st))
    if cookie:
        for m in _COOKIE_EXPIRY_RE.finditer(cookie):
            ts = normalize_epoch(m.group(1))
            if ts is not None:
                found.append((ts, "cookie"))
        found.extend((ts, "token") for ts in _jwt_expiries(cookie))
        found.extend((ts, "cookie") for ts in _policy_expiries(cookie))
    if not found:
        return None, None
    return min(found, key=lambda f: f[0])


def earliest_expiry(streams: List[Dict[str, Any]]) -> Tuple[Optional[float], Optional[str]]:
    best: Tuple[Optional[float], Optional[str]] = (None, None)
    for st in streams:
        ts, kind = stream_expiry(st)
        if ts is not None and (best[0] is None or ts < best[0]):
            best = (ts, kind)
    return best


def candidate_unusable_reason(
    st: Dict[str, Any], now_wall: Optional[float] = None, margin: Optional[float] = None
) -> Optional[str]:
    """Deterministic reason a candidate is unusable, or None.

    A candidate with no detectable expiry is NOT claimed valid; it is simply not
    provably invalid.
    """
    url = str(st.get("url") or "").strip()
    if not url:
        return "empty_url"
    try:
        parts = urlsplit(url)
    except Exception:
        return "malformed_url"
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return "malformed_url"
    if parts.path.lower().endswith(".mpd") and not parts.query and not _cookie_text(st).strip():
        return "missing_signed_cookie"
    ts, kind = stream_expiry(st)
    if ts is not None:
        now = time.time() if now_wall is None else now_wall
        m = safety_margin_sec() if margin is None else margin
        if ts - now <= m:
            return f"{kind}_expired"
    return None


def cache_ttl(streams: List[Dict[str, Any]], default_ttl: float, margin: Optional[float] = None,
              now_wall: Optional[float] = None) -> Tuple[float, Optional[float], Optional[str]]:
    """Return (ttl_seconds, absolute_deadline_wall_or_None, expiry_kind).

    ttl <= 0 means the entry must not be cached. ttl never exceeds 900s.
    """
    now = time.time() if now_wall is None else now_wall
    m = safety_margin_sec() if margin is None else margin
    ttl = min(float(default_ttl), MAX_STREAM_CACHE_TTL_SEC)
    ts, kind = earliest_expiry(streams)
    if ts is None:
        return ttl, None, None
    deadline = ts - m
    remaining = deadline - now
    if remaining <= 0:
        return 0.0, deadline, kind
    return min(ttl, remaining), deadline, kind
