"""Central, optional outbound proxy configuration for MovieBox upstream requests.

Only the upstream HTTP session (curl_cffi or httpx) uses this. Incoming requests to this
API and unrelated local operations are never proxied. Disabled when MOVIEBOX_PROXY_URL is unset.
The proxy URL may contain credentials: it must only come from the environment and is never logged.
"""
import os
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

ENV_VAR = "MOVIEBOX_PROXY_URL"
_ALLOWED_SCHEMES = {"http", "https", "socks5", "socks5h", "socks4"}


def get_proxy_url(env: Optional[Dict[str, str]] = None) -> Optional[str]:
    value = (env if env is not None else os.environ).get(ENV_VAR, "").strip()
    if not value:
        return None
    if urlsplit(value).scheme.lower() not in _ALLOWED_SCHEMES:
        raise ValueError(f"{ENV_VAR} must start with one of: {', '.join(sorted(_ALLOWED_SCHEMES))}://")
    return value


def curl_cffi_kwargs(proxy_url: Optional[str]) -> Dict[str, Any]:
    """kwargs for curl_cffi.requests.Session(...)."""
    return {"proxies": {"http": proxy_url, "https": proxy_url}} if proxy_url else {}


def httpx_kwargs(proxy_url: Optional[str]) -> Dict[str, Any]:
    """kwargs for httpx.Client(...) (httpx >= 0.26 uses `proxy=`)."""
    return {"proxy": proxy_url} if proxy_url else {}


def redacted_description(proxy_url: Optional[str]) -> Dict[str, Any]:
    """Safe-to-expose summary: never includes username, password, or path."""
    if not proxy_url:
        return {"enabled": False}
    parts = urlsplit(proxy_url)
    return {"enabled": True, "scheme": parts.scheme.lower(), "host": parts.hostname, "port": parts.port}
