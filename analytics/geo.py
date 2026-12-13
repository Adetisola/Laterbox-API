"""Privacy-safe Nigerian state-level geographic analytics enrichment and aggregation.

Derives coarse state-level estimates strictly from trusted Vercel edge request headers
(`x-vercel-ip-country`, `x-vercel-ip-country-region`). Never persists raw IP addresses,
GPS coordinates, city/postal history, or per-installation location trails.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Literal, Mapping, Optional

from analytics.models import LIVE_SESSION_WINDOW_MS

GEO_LIVE_TTL_MS = 15 * 60 * 1000  # 15 minutes max retention on temporary live-session docs
GEO_LOCATION_SOURCE = "vercel_ip_country_region"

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


def is_trusted_vercel_request(headers: Mapping[str, str]) -> bool:
    """Only trust `x-vercel-ip-*` headers when running behind Vercel's edge proxy."""
    if os.environ.get("VERCEL", "").strip() == "1":
        return True
    # Vercel injects `x-vercel-id` on every edge-routed request.
    lower = {str(k).lower(): str(v) for k, v in headers.items()}
    return bool(lower.get("x-vercel-id", "").strip())


def normalize_nigeria_state_code(raw_region: Optional[str]) -> Optional[str]:
    """Normalize a Vercel `x-vercel-ip-country-region` value (e.g. 'LA' or 'NG-LA') to ISO 3166-2:NG."""
    if not raw_region:
        return None
    clean = str(raw_region).strip().upper()
    if not clean:
        return None
    if clean.startswith("NG-"):
        clean = clean[3:]
    if not _ISO_REGION_RE.match(clean):
        return None
    candidate = f"NG-{clean}"
    return candidate if candidate in NIGERIA_STATES else None


def extract_trusted_geo_context(
    headers: Optional[Mapping[str, str]],
    *,
    trust_headers: Optional[bool] = None,
) -> GeoContext:
    """Derive a coarse Nigerian state classification from trusted Vercel geolocation headers."""
    if not headers:
        return UNMAPPED_GEO
    trusted = is_trusted_vercel_request(headers) if trust_headers is None else bool(trust_headers)
    if not trusted:
        return UNMAPPED_GEO

    lower = {str(k).lower(): str(v) for k, v in headers.items()}
    raw_country = lower.get("x-vercel-ip-country", "").strip().upper()
    if not raw_country or not _ISO_COUNTRY_RE.match(raw_country):
        return UNMAPPED_GEO

    if raw_country != "NG":
        return GeoContext(kind="outside_ng", state_code=None)

    raw_region = lower.get("x-vercel-ip-country-region", "").strip()
    state_code = normalize_nigeria_state_code(raw_region)
    if state_code is None:
        return UNMAPPED_GEO

    return GeoContext(kind="ng_state", state_code=state_code)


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
        "locationSource": GEO_LOCATION_SOURCE,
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
