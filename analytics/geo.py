"""Privacy-safe Nigerian state-level geographic analytics enrichment and aggregation.

Derives coarse state-level estimates strictly from trusted Vercel edge request headers
(`x-vercel-ip-country`, `x-vercel-ip-country-region`). Never persists raw IP addresses,
GPS coordinates, city/postal history, or per-installation location trails.
"""

from __future__ import annotations

import ipaddress
import os
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional

from analytics.models import LIVE_SESSION_WINDOW_MS

GEO_LIVE_TTL_MS = 15 * 60 * 1000  # 15 minutes max retention on temporary live-session docs
GEO_LOCATION_SOURCE = "vercel_ip_country_region"
GEO_LOCATION_SOURCE_MMDB = "ec2_offline_geoip_mmdb"
GEO_LOCATION_SOURCE_CLOUDFLARE = "cloudflare_ip_country_region"
DEFAULT_GEOIP_MMDB_PATH = "/var/lib/laterbox/geoip/dbip-city-lite.mmdb"

_MMDB_LOCK = threading.Lock()
_MMDB_READER: Optional[Any] = None
_MMDB_PATH_LOADED: Optional[str] = None
_MMDB_OPEN_FAILED_PATH: Optional[str] = None

GeoKind = Literal["ng_state", "unmapped", "outside_ng"]
GeoWindowKey = Literal["live", "2h", "12h", "24h"]

# Canonical ISO 3166-2:NG subdivision table — all 36 Nigerian states + Federal Capital Territory (37 total).
NIGERIA_STATES: Dict[str, str] = {
    "NG-AB": "Abia",
    "NG-AD": "Adamawa",
    "NG-AK": "Akwa Ibom",
    "NG-AN": "Anambra",
    "NG-BA": "Bauchi",
    "NG-BY": "Bayelsa",
    "NG-BE": "Benue",
    "NG-BO": "Borno",
    "NG-CR": "Cross River",
    "NG-DE": "Delta",
    "NG-EB": "Ebonyi",
    "NG-ED": "Edo",
    "NG-EK": "Ekiti",
    "NG-EN": "Enugu",
    "NG-FC": "Federal Capital Territory",
    "NG-GO": "Gombe",
    "NG-IM": "Imo",
    "NG-JI": "Jigawa",
    "NG-KD": "Kaduna",
    "NG-KN": "Kano",
    "NG-KT": "Katsina",
    "NG-KE": "Kebbi",
    "NG-KO": "Kogi",
    "NG-KW": "Kwara",
    "NG-LA": "Lagos",
    "NG-NA": "Nasarawa",
    "NG-NI": "Niger",
    "NG-OG": "Ogun",
    "NG-ON": "Ondo",
    "NG-OS": "Osun",
    "NG-OY": "Oyo",
    "NG-PL": "Plateau",
    "NG-RI": "Rivers",
    "NG-SO": "Sokoto",
    "NG-TA": "Taraba",
    "NG-YO": "Yobe",
    "NG-ZA": "Zamfara",
}

assert len(NIGERIA_STATES) == 37

_NIGERIA_STATE_NAME_TO_CODE: Dict[str, str] = {
    name.lower(): code for code, name in NIGERIA_STATES.items()
}
_NIGERIA_STATE_NAME_TO_CODE.update(
    {
        "abuja": "NG-FC",
        "abuja federal capital territory": "NG-FC",
        "fct": "NG-FC",
        "fct abuja": "NG-FC",
        "federal capital territory abuja": "NG-FC",
        "nassarawa": "NG-NA",
        "nassarawa state": "NG-NA",
        "akwa ibom state": "NG-AK",
        "cross river state": "NG-CR",
        "lagos state": "NG-LA",
        "rivers state": "NG-RI",
        "oyo state": "NG-OY",
        "ogun state": "NG-OG",
        "kano state": "NG-KN",
        "kaduna state": "NG-KD",
        "enugu state": "NG-EN",
        "anambra state": "NG-AN",
        "delta state": "NG-DE",
        "edo state": "NG-ED",
        "imo state": "NG-IM",
        "abia state": "NG-AB",
    }
)

_ISO_COUNTRY_RE = re.compile(r"^[A-Z]{2}$")
_ISO_REGION_RE = re.compile(r"^[A-Z0-9]{1,4}$")

# Events that count as qualifying historical geographic activity (heartbeats excluded).
GEO_ACTIVITY_EVENT_TYPES = frozenset(
    {
        "app_session_started",
        "screen_viewed",
        "feature_used",
        "app_error_observed",
    }
)


@dataclass(frozen=True)
class GeoContext:
    kind: GeoKind
    state_code: Optional[str] = None
    source: str = GEO_LOCATION_SOURCE

    @property
    def is_ng_state(self) -> bool:
        return self.kind == "ng_state" and self.state_code in NIGERIA_STATES


UNMAPPED_GEO = GeoContext(kind="unmapped", state_code=None)


def resolve_active_geo_location_source() -> str:
    """Return the geo resolution provider active in the current deployment environment."""
    if is_trusted_vercel_request({}):
        return GEO_LOCATION_SOURCE
    if is_trusted_cloudflare_request():
        return GEO_LOCATION_SOURCE_CLOUDFLARE
    if _get_mmdb_reader() is not None:
        return GEO_LOCATION_SOURCE_MMDB
    return "unconfigured"


def is_trusted_vercel_request(headers: Mapping[str, str]) -> bool:
    """Only trust `x-vercel-ip-*` headers when explicitly running inside Vercel (`VERCEL=1`)."""
    del headers  # Never trust self-asserted `x-vercel-id` headers behind non-Vercel proxies.
    return os.environ.get("VERCEL", "").strip() == "1"


def is_trusted_cloudflare_request() -> bool:
    """Only trust `cf-*` geolocation/IP headers when explicitly opted in via environment."""
    return os.environ.get("LATERBOX_TRUST_CLOUDFLARE_HEADERS", "").strip() == "1"


def normalize_nigeria_state_code(raw_region: Optional[str]) -> Optional[str]:
    """Normalize an ISO subdivision code (e.g. 'LA', 'NG-LA') or state name (e.g. 'Lagos', 'Abuja') to ISO 3166-2:NG."""
    if not raw_region:
        return None
    raw_str = str(raw_region).strip()
    if not raw_str:
        return None
    clean = raw_str.upper()
    if clean.startswith("NG-"):
        clean = clean[3:]
    if _ISO_REGION_RE.match(clean):
        candidate = f"NG-{clean}"
        if candidate in NIGERIA_STATES:
            return candidate
    # Match full or aliased state names returned by offline GeoIP databases (DB-IP Lite / GeoLite2).
    lowered = re.sub(r"\s+", " ", raw_str.lower()).strip()
    if lowered in _NIGERIA_STATE_NAME_TO_CODE:
        return _NIGERIA_STATE_NAME_TO_CODE[lowered]
    if lowered.endswith(" state"):
        stripped = lowered[: -len(" state")].strip()
        if stripped in _NIGERIA_STATE_NAME_TO_CODE:
            return _NIGERIA_STATE_NAME_TO_CODE[stripped]
    return None


def _get_mmdb_reader() -> Optional[Any]:
    global _MMDB_READER, _MMDB_PATH_LOADED, _MMDB_OPEN_FAILED_PATH
    path = os.environ.get("LATERBOX_GEOIP_DB_PATH", DEFAULT_GEOIP_MMDB_PATH).strip()
    if not path:
        return None
    with _MMDB_LOCK:
        if _MMDB_READER is not None and _MMDB_PATH_LOADED == path:
            return _MMDB_READER
        if _MMDB_OPEN_FAILED_PATH == path:
            return None
        if not Path(path).is_file():
            return None
        try:
            import maxminddb

            reader = maxminddb.open_database(path)
            _MMDB_READER = reader
            _MMDB_PATH_LOADED = path
            return reader
        except Exception:
            _MMDB_OPEN_FAILED_PATH = path
            return None


def reset_geoip_reader_for_testing() -> None:
    global _MMDB_READER, _MMDB_PATH_LOADED, _MMDB_OPEN_FAILED_PATH
    with _MMDB_LOCK:
        if _MMDB_READER is not None:
            try:
                _MMDB_READER.close()
            except Exception:
                pass
        _MMDB_READER = None
        _MMDB_PATH_LOADED = None
        _MMDB_OPEN_FAILED_PATH = None


def _parse_canonical_global_ip(raw_ip: str) -> Optional[str]:
    cleaned = (raw_ip or "").strip()
    if not cleaned:
        return None
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return str(addr) if addr.is_global else None


def _is_peer_trusted_for_geo(peer_ip: Optional[str]) -> Optional[bool]:
    if peer_ip is None:
        return None
    import security

    return security._is_trusted_proxy_peer(peer_ip)


def _extract_public_client_ip(
    headers: Mapping[str, str],
    client_ip: Optional[str] = None,
    *,
    peer_ip: Optional[str] = None,
) -> Optional[str]:
    """Extract a trusted public client IP for ephemeral in-memory GeoIP lookup (never stored).

    Never blindly trusts spoofable forwarding headers (`cf-connecting-ip`, `x-forwarded-for`,
    `x-real-ip`) from untrusted peers. Only trusts `cf-connecting-ip` when `cf-ray` is present
    and the immediate TCP peer is a trusted proxy.
    """
    lower = {str(k).lower(): str(v) for k, v in headers.items()}
    effective_peer = peer_ip if peer_ip is not None else client_ip
    peer_trusted = _is_peer_trusted_for_geo(effective_peer)
    cf_trusted = is_trusted_cloudflare_request()

    # 1. Cloudflare connecting IP is only honored when explicitly opted in, cf-ray is present, AND peer is trusted
    if cf_trusted and peer_trusted is True and lower.get("cf-ray", "").strip():
        cf_ip = _parse_canonical_global_ip(lower.get("cf-connecting-ip", ""))
        if cf_ip:
            return cf_ip

    # 2. When a resolved client_ip was supplied (e.g. from security.resolve_trusted_client_ip),
    # trust ONLY that resolved IP and never fall through to raw forwarding headers.
    if client_ip is not None:
        return _parse_canonical_global_ip(str(client_ip))

    # 3. Only fall back to forwarding headers when the peer is trusted (or omitted in direct unit calls)
    if peer_trusted is False:
        return None

    candidates: List[str] = []
    if cf_trusted and lower.get("cf-ray", "").strip():
        raw_cf = lower.get("cf-connecting-ip", "").strip()
        if raw_cf:
            candidates.append(raw_cf)
    for hdr in ("x-forwarded-for", "x-real-ip"):
        raw = lower.get(hdr, "").strip()
        if raw:
            candidates.extend(part.strip() for part in raw.split(",") if part.strip())
    for raw_ip in candidates:
        pub = _parse_canonical_global_ip(raw_ip)
        if pub:
            return pub
    return None


def _lookup_geo_from_mmdb(raw_ip: str) -> GeoContext:
    reader = _get_mmdb_reader()
    if reader is None:
        return UNMAPPED_GEO
    try:
        rec = reader.get(raw_ip)
    except Exception:
        return UNMAPPED_GEO
    if not isinstance(rec, dict):
        return UNMAPPED_GEO
    country_obj = rec.get("country") or rec.get("registered_country") or {}
    iso_country = str(country_obj.get("iso_code") or "").strip().upper()
    if not iso_country or not _ISO_COUNTRY_RE.match(iso_country):
        return UNMAPPED_GEO
    if iso_country != "NG":
        return GeoContext(kind="outside_ng", state_code=None, source=GEO_LOCATION_SOURCE_MMDB)
    subdivisions = rec.get("subdivisions") or []
    if isinstance(subdivisions, list):
        for sub in subdivisions:
            if not isinstance(sub, dict):
                continue
            iso_sub = sub.get("iso_code")
            code = normalize_nigeria_state_code(iso_sub)
            if code:
                return GeoContext(kind="ng_state", state_code=code, source=GEO_LOCATION_SOURCE_MMDB)
            names = sub.get("names")
            if isinstance(names, dict):
                code = normalize_nigeria_state_code(names.get("en"))
                if code:
                    return GeoContext(kind="ng_state", state_code=code, source=GEO_LOCATION_SOURCE_MMDB)
    city_names = (rec.get("city") or {}).get("names")
    if isinstance(city_names, dict):
        code = normalize_nigeria_state_code(city_names.get("en"))
        if code:
            return GeoContext(kind="ng_state", state_code=code, source=GEO_LOCATION_SOURCE_MMDB)
    return GeoContext(kind="unmapped", state_code=None, source=GEO_LOCATION_SOURCE_MMDB)


def extract_trusted_geo_context(
    headers: Optional[Mapping[str, str]],
    *,
    trust_headers: Optional[bool] = None,
    client_ip: Optional[str] = None,
    peer_ip: Optional[str] = None,
) -> GeoContext:
    """Derive a coarse Nigerian state classification from Vercel/Cloudflare headers or offline EC2 GeoIP MMDB."""
    hdrs = headers or {}
    lower = {str(k).lower(): str(v) for k, v in hdrs.items()}
    effective_peer = peer_ip if peer_ip is not None else client_ip
    peer_trusted = _is_peer_trusted_for_geo(effective_peer)

    # 1. Trusted Vercel edge headers
    trusted_vercel = is_trusted_vercel_request(hdrs) if trust_headers is None else bool(trust_headers)
    if trusted_vercel and peer_trusted is not False:
        raw_country = lower.get("x-vercel-ip-country", "").strip().upper()
        if raw_country and _ISO_COUNTRY_RE.match(raw_country):
            if raw_country != "NG":
                return GeoContext(kind="outside_ng", state_code=None, source=GEO_LOCATION_SOURCE)
            state_code = normalize_nigeria_state_code(lower.get("x-vercel-ip-country-region", ""))
            if state_code is not None:
                return GeoContext(kind="ng_state", state_code=state_code, source=GEO_LOCATION_SOURCE)
            return UNMAPPED_GEO

    # 2. Cloudflare edge headers (only when explicitly opted in via env, cf-ray is present, AND peer is trusted)
    cf_country = lower.get("cf-ipcountry", "").strip().upper()
    if (
        is_trusted_cloudflare_request()
        and cf_country
        and _ISO_COUNTRY_RE.match(cf_country)
        and lower.get("cf-ray", "").strip()
        and peer_trusted is True
    ):
        if cf_country != "NG":
            return GeoContext(kind="outside_ng", state_code=None, source=GEO_LOCATION_SOURCE_CLOUDFLARE)
        state_code = normalize_nigeria_state_code(
            lower.get("cf-region-code", "") or lower.get("cf-region", "")
        )
        if state_code is not None:
            return GeoContext(kind="ng_state", state_code=state_code, source=GEO_LOCATION_SOURCE_CLOUDFLARE)

    # 3. Offline EC2 GeoIP MMDB lookup using ephemeral in-memory client IP (never stored)
    if trust_headers is not False:
        pub_ip = _extract_public_client_ip(hdrs, client_ip=client_ip, peer_ip=peer_ip)
        if pub_ip:
            return _lookup_geo_from_mmdb(pub_ip)

    return UNMAPPED_GEO


def _merge_geo_hourly_bucket(
    dest_states: Dict[str, Dict[str, Any]],
    totals: Dict[str, int],
    geo_bucket: Mapping[str, Any],
) -> None:
    if not isinstance(geo_bucket, Mapping):
        return
    totals["unmappedEvents"] += int(geo_bucket.get("unmappedEvents", 0) or 0)
    totals["unmappedErrorEvents"] += int(geo_bucket.get("unmappedErrorEvents", 0) or 0)
    totals["outsideNigeriaEvents"] += int(geo_bucket.get("outsideNigeriaEvents", 0) or 0)
    totals["outsideNigeriaErrorEvents"] += int(geo_bucket.get("outsideNigeriaErrorEvents", 0) or 0)

    raw_states = geo_bucket.get("states")
    if not isinstance(raw_states, Mapping):
        return
    for raw_code, raw_counts in raw_states.items():
        code = str(raw_code).strip().upper()
        if code not in NIGERIA_STATES or not isinstance(raw_counts, Mapping):
            continue
        entry = dest_states.setdefault(
            code,
            {
                "activityEvents": 0,
                "sessionsStarted": 0,
                "screenViews": 0,
                "featureUses": 0,
                "errorEvents": 0,
                "errors": {},
            },
        )
        entry["activityEvents"] += int(raw_counts.get("activityEvents", 0) or 0)
        entry["sessionsStarted"] += int(raw_counts.get("sessionsStarted", 0) or 0)
        entry["screenViews"] += int(raw_counts.get("screenViews", 0) or 0)
        entry["featureUses"] += int(raw_counts.get("featureUses", 0) or 0)
        entry["errorEvents"] += int(raw_counts.get("errorEvents", 0) or 0)
        raw_errs = raw_counts.get("errors")
        if isinstance(raw_errs, Mapping):
            err_dst = entry["errors"]
            for err_cat, err_cnt in raw_errs.items():
                k = str(err_cat).strip()
                if k:
                    err_dst[k] = int(err_dst.get(k, 0) or 0) + int(err_cnt or 0)


def _format_state_row(
    code: str,
    *,
    activity_events: int = 0,
    sessions_started: int = 0,
    screen_views: int = 0,
    feature_uses: int = 0,
    error_events: int = 0,
    error_categories: Optional[Mapping[str, int]] = None,
    active_sessions: Optional[int] = None,
) -> Dict[str, Any]:
    error_rate: Optional[float] = None
    if activity_events > 0:
        error_rate = round((error_events / float(activity_events)) * 100.0, 2)
    top_errors = [
        {"category": k, "count": int(v)}
        for k, v in sorted(
            (error_categories or {}).items(),
            key=lambda kv: (-int(kv[1]), kv[0]),
        )[:4]
        if int(v) > 0
    ]
    return {
        "code": code,
        "name": NIGERIA_STATES[code],
        "activityEvents": int(activity_events),
        "sessionsStarted": int(sessions_started),
        "screenViews": int(screen_views),
        "featureUses": int(feature_uses),
        "errorEvents": int(error_events),
        "errorRatePercent": error_rate,
        "activeSessions": active_sessions,
        "topErrorCategories": top_errors,
    }


def _coverage_payload(
    *,
    mapped: int,
    unmapped: int,
    outside_ng: int,
) -> Dict[str, Any]:
    # Coverage % = share of Nigeria-eligible (mapped + unmapped) signals mapped to a state.
    ng_total = mapped + unmapped
    pct = round((mapped / float(ng_total)) * 100.0, 1) if ng_total > 0 else None
    return {
        "mappedEvents": int(mapped),
        "unmappedEvents": int(unmapped),
        "outsideNigeriaEvents": int(outside_ng),
        "coveragePercent": pct,
    }


def build_historical_geo_window(
    window_key: Literal["2h", "12h", "24h"],
    *,
    hours_count: int,
    now_dt: datetime,
    hourly_geo_by_key: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Aggregate state-level activity and errors across the last `hours_count` UTC hour buckets."""
    start_dt = (now_dt - timedelta(hours=hours_count - 1)).replace(minute=0, second=0, microsecond=0)
    states_acc: Dict[str, Dict[str, Any]] = {}
    totals = {
        "unmappedEvents": 0,
        "unmappedErrorEvents": 0,
        "outsideNigeriaEvents": 0,
        "outsideNigeriaErrorEvents": 0,
    }

    for offset in range(hours_count):
        hr_dt = now_dt - timedelta(hours=offset)
        hr_key = hr_dt.strftime("%Y-%m-%dT%H")
        bucket = hourly_geo_by_key.get(hr_key)
        if bucket:
            _merge_geo_hourly_bucket(states_acc, totals, bucket)

    mapped_events = sum(int(v["activityEvents"]) for v in states_acc.values())
    mapped_errors = sum(int(v["errorEvents"]) for v in states_acc.values())

    state_rows = [
        _format_state_row(
            code,
            activity_events=vals["activityEvents"],
            sessions_started=vals["sessionsStarted"],
            screen_views=vals["screenViews"],
            feature_uses=vals["featureUses"],
            error_events=vals["errorEvents"],
            error_categories=vals["errors"],
            active_sessions=None,
        )
        for code, vals in states_acc.items()
        if vals["activityEvents"] > 0 or vals["errorEvents"] > 0
    ]
    state_rows.sort(key=lambda r: (-r["activityEvents"], -r["errorEvents"], r["name"]))

    return {
        "window": window_key,
        "windowStartIso": start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "windowEndIso": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "totalActivityEvents": mapped_events + totals["unmappedEvents"],
        "totalErrorEvents": mapped_errors + totals["unmappedErrorEvents"],
        "totalActiveSessions": None,
        "statesWithActivity": sum(1 for r in state_rows if r["activityEvents"] > 0),
        "statesWithErrors": sum(1 for r in state_rows if r["errorEvents"] > 0),
        "coverage": _coverage_payload(
            mapped=mapped_events,
            unmapped=totals["unmappedEvents"],
            outside_ng=totals["outsideNigeriaEvents"],
        ),
        "states": state_rows,
    }


def build_live_geo_window(
    *,
    now_dt: datetime,
    live_state_counts: Mapping[str, int],
    unmapped_sessions: int,
    outside_ng_sessions: int,
    recent_error_by_state: Optional[Mapping[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build the Active Now (5-minute live session) geographic window."""
    start_dt = now_dt - timedelta(milliseconds=LIVE_SESSION_WINDOW_MS)
    mapped_sessions = 0
    state_rows: List[Dict[str, Any]] = []
    err_map = recent_error_by_state or {}

    all_codes = set(live_state_counts.keys())
    for code in all_codes:
        if code not in NIGERIA_STATES:
            continue
        sess_cnt = int(live_state_counts.get(code, 0) or 0)
        if sess_cnt <= 0:
            continue
        mapped_sessions += sess_cnt
        err_info = err_map.get(code) or {}
        err_cnt = int(err_info.get("errorEvents", 0) or 0)
        act_cnt = int(err_info.get("activityEvents", 0) or 0)
        state_rows.append(
            _format_state_row(
                code,
                activity_events=act_cnt,
                sessions_started=int(err_info.get("sessionsStarted", 0) or 0),
                screen_views=int(err_info.get("screenViews", 0) or 0),
                feature_uses=int(err_info.get("featureUses", 0) or 0),
                error_events=err_cnt,
                error_categories=err_info.get("errors"),
                active_sessions=sess_cnt,
            )
        )

    state_rows.sort(key=lambda r: (-(r["activeSessions"] or 0), -r["activityEvents"], r["name"]))

    return {
        "window": "live",
        "windowStartIso": start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "windowEndIso": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "totalActivityEvents": None,
        "totalErrorEvents": sum(r["errorEvents"] for r in state_rows),
        "totalActiveSessions": mapped_sessions + int(unmapped_sessions),
        "statesWithActivity": len(state_rows),
        "statesWithErrors": sum(1 for r in state_rows if r["errorEvents"] > 0),
        "coverage": _coverage_payload(
            mapped=mapped_sessions,
            unmapped=int(unmapped_sessions),
            outside_ng=int(outside_ng_sessions),
        ),
        "states": state_rows,
    }


def build_geo_activity_payload(
    *,
    now_dt: datetime,
    hourly_geo_by_key: Mapping[str, Mapping[str, Any]],
    live_state_counts: Mapping[str, int],
    live_unmapped_sessions: int,
    live_outside_ng_sessions: int,
    is_stale: bool = False,
    truncated: bool = False,
) -> Dict[str, Any]:
    """Build the complete, privacy-safe multi-window `geoActivity` block for Control Centre."""
    w2h = build_historical_geo_window("2h", hours_count=2, now_dt=now_dt, hourly_geo_by_key=hourly_geo_by_key)
    w12h = build_historical_geo_window("12h", hours_count=12, now_dt=now_dt, hourly_geo_by_key=hourly_geo_by_key)
    w24h = build_historical_geo_window("24h", hours_count=24, now_dt=now_dt, hourly_geo_by_key=hourly_geo_by_key)

    # Provide recent 2h error context alongside Active Now counts (never inflates session counts).
    recent_err_by_state = {
        row["code"]: {
            "activityEvents": row["activityEvents"],
            "sessionsStarted": row["sessionsStarted"],
            "screenViews": row["screenViews"],
            "featureUses": row["featureUses"],
            "errorEvents": row["errorEvents"],
            "errors": {item["category"]: item["count"] for item in row.get("topErrorCategories", [])},
        }
        for row in w2h["states"]
    }
    wlive = build_live_geo_window(
        now_dt=now_dt,
        live_state_counts=live_state_counts,
        unmapped_sessions=live_unmapped_sessions,
        outside_ng_sessions=live_outside_ng_sessions,
        recent_error_by_state=recent_err_by_state,
    )

    return {
        "generatedAt": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "locationSource": resolve_active_geo_location_source(),
        "liveWindowMinutes": LIVE_SESSION_WINDOW_MS // 60_000,
        "supportedStatesCount": len(NIGERIA_STATES),
        "isStale": bool(is_stale),
        "truncated": bool(truncated),
        "windows": {
            "live": wlive,
            "2h": w2h,
            "12h": w12h,
            "24h": w24h,
        },
    }
