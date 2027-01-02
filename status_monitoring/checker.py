"""Service health probe & telemetry evaluation engine for Laterbox System Status.

Design principles:
- Combines real production telemetry (analytics error/latency rollups, Firestore quota telemetry,
  EI catalog sync state, Model Gateway metrics) with bounded read-only probes (<= 4.5s timeout).
- Zero billable Gemini calls, zero full Firestore collection scans, zero streaming-code edits.
- Never fabricates operational health when telemetry is absent (especially playback delivery).
- Applies anti-flapping logic against previous failure streaks.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from status_monitoring.models import (
    ServiceCheckResult,
    ServiceStatus,
    StatusCheckRun,
    apply_anti_flapping,
    compute_overall_platform_status,
    sanitize_diagnostic,
)
from status_monitoring.repository import _iso_from_ms, _utc_now_ms

logger = logging.getLogger("laterbox_status_checker")

PROBE_TIMEOUT_SEC = 4.5
DEGRADED_LATENCY_MS = 2500
CATALOGUE_DEGRADED_LATENCY_MS = 4500
FIRESTORE_DEGRADED_LATENCY_MS = 2500


def _extract_error_map(analytics_overview: Optional[Dict[str, Any]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    if not isinstance(analytics_overview, dict):
        return out
    for item in analytics_overview.get("errorBreakdown") or []:
        if isinstance(item, dict) and item.get("id"):
            out[str(item["id"])] = int(item.get("count", 0) or 0)
    return out


def _extract_perf_map(analytics_overview: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not isinstance(analytics_overview, dict):
        return out
    for item in analytics_overview.get("performanceSummary") or []:
        if isinstance(item, dict) and item.get("id"):
            out[str(item["id"])] = item
    return out


def _extract_feature_map(analytics_overview: Optional[Dict[str, Any]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    if not isinstance(analytics_overview, dict):
        return out
    for item in analytics_overview.get("topFeatures") or []:
        if isinstance(item, dict) and item.get("id"):
            out[str(item["id"])] = int(item.get("count", 0) or 0)
    return out


def _extract_probe_subject_from_home(data: Dict[str, Any]) -> Optional[str]:
    """Extracts a single movie subjectId from the home catalogue payload for read-only stream probing."""
    inner = data.get("data") if isinstance(data, dict) else None
    if not isinstance(inner, dict):
        return None
    for op in inner.get("operatingList") or []:
        if not isinstance(op, dict):
            continue
        for item in op.get("subjects") or op.get("items") or []:
            if not isinstance(item, dict):
                continue
            sid = str(item.get("subjectId") or item.get("subject_id") or "").strip()
            stype = item.get("subjectType")
            if sid and (stype in (1, "1", None)):
                return sid
    return None


def _is_transient_connection_error(exc: BaseException) -> bool:
    """Identifies stale keep-alive / pooled socket drops that merit one clean retry."""
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    name = type(exc).__name__
    return name in (
        "RemoteProtocolError",
        "ReadError",
        "WriteError",
        "ConnectError",
        "LocalProtocolError",
        "ProtocolError",
        "ChunkedEncodingError",
    )


def _catalogue_failure_priority(failure_category: Optional[str]) -> int:
    if not failure_category:
        return 0
    if failure_category == "probe_exception":
        return 1
    if failure_category == "upstream_rate_limit":
        return 2
    # Concrete HTTP 4xx/5xx or malformed payload carries stronger signal than a backup probe_exception.
    return 3


def _default_catalogue_probe() -> Tuple[bool, Optional[int], str, Optional[str], Optional[str]]:
    """Bounded read-only probe of upstream MovieBox home catalogue endpoint.
    Returns (ok, latency_ms, diagnostic, failure_category, sample_movie_subject_id).
    Retries once on transient pooled keep-alive connection drops (e.g. RemoteProtocolError)
    after resetting the HTTP session, and falls through to backup candidate hosts.
    """
    t0 = time.perf_counter()
    try:
        import api as _api

        eng = _api._get_engine()
        urls = eng._h5_bff_candidate_urls("/home?host=moviebox.ph")
        if not urls:
            return (False, None, "No upstream catalogue host configured.", "config_missing", None)
        headers = {"User-Agent": _api.WEB_USER_AGENT, "Referer": "https://moviebox.ph/"}
        last_failure: Optional[Tuple[bool, Optional[int], str, Optional[str], Optional[str]]] = None

        def _record_failure(candidate: Tuple[bool, Optional[int], str, Optional[str], Optional[str]]) -> None:
            nonlocal last_failure
            if last_failure is None or _catalogue_failure_priority(candidate[3]) >= _catalogue_failure_priority(last_failure[3]):
                last_failure = candidate

        any_non_cooled = False
        for url in urls:
            if eng._host_cooldown_remaining(url) > 0:
                _record_failure(
                    (
                        False,
                        int((time.perf_counter() - t0) * 1000),
                        "Upstream catalogue host in rate-limit cooldown (HTTP 429).",
                        "upstream_rate_limit",
                        None,
                    )
                )
                continue
            any_non_cooled = True
            resp = None
            attempt_t0 = time.perf_counter()
            for attempt in range(2):
                attempt_t0 = time.perf_counter()
                try:
                    try:
                        resp = eng._http_get(
                            url,
                            headers=headers,
                            timeout=PROBE_TIMEOUT_SEC,
                            retry_transient=False,
                        )
                    except TypeError:
                        resp = eng._http_get(
                            url,
                            headers=headers,
                            timeout=PROBE_TIMEOUT_SEC,
                        )
                    break
                except Exception as exc:
                    if attempt == 0 and _is_transient_connection_error(exc):
                        reset_fn = getattr(eng, "reset_http_session", None)
                        if callable(reset_fn):
                            try:
                                reset_fn()
                            except Exception:
                                pass
                        continue
                    lat_ms = int((time.perf_counter() - attempt_t0) * 1000)
                    _record_failure(
                        (
                            False,
                            lat_ms,
                            f"Catalogue probe error ({type(exc).__name__}).",
                            "probe_exception",
                            None,
                        )
                    )
                    resp = None
                    break
            if resp is None:
                continue
            lat_ms = int((time.perf_counter() - attempt_t0) * 1000)
            code = int(getattr(resp, "status_code", 0) or 0)
            if code == 200:
                try:
                    data = resp.json()
                except Exception:
                    _record_failure((False, lat_ms, "Upstream catalogue returned malformed JSON.", "malformed_payload", None))
                    continue
                if isinstance(data, dict) and isinstance(data.get("data"), dict):
                    sample_sid = _extract_probe_subject_from_home(data)
                    return (True, lat_ms, f"Upstream catalogue responded HTTP 200 ({lat_ms}ms).", None, sample_sid)
                _record_failure((False, lat_ms, "Upstream catalogue returned malformed payload.", "malformed_payload", None))
                continue
            if code == 429:
                _record_failure((False, lat_ms, "Upstream catalogue rate-limited (HTTP 429).", "upstream_rate_limit", None))
                continue
            _record_failure((False, lat_ms, f"Upstream catalogue returned HTTP {code}.", f"http_{code}", None))
        if last_failure is not None:
            return last_failure
        if not any_non_cooled:
            return (
                False,
                int((time.perf_counter() - t0) * 1000),
                "Upstream catalogue host in rate-limit cooldown (HTTP 429).",
                "upstream_rate_limit",
                None,
            )
        return (False, int((time.perf_counter() - t0) * 1000), "Upstream catalogue probe failed.", "probe_exception", None)
    except Exception as exc:
        lat_ms = int((time.perf_counter() - t0) * 1000)
        return (False, lat_ms, f"Catalogue probe error ({type(exc).__name__}).", "probe_exception", None)


def _default_stream_and_cdn_probe(
    sample_subject_id: Optional[str] = None,
) -> Tuple[
    Optional[Tuple[bool, Optional[int], str, Optional[str]]],
    Optional[Tuple[bool, Optional[int], str, Optional[str]]],
]:
    """
    Bounded read-only synthetic probe of stream resolution + CDN HEAD/range reachability.
    - Never modifies streaming logic, never downloads video content, never logs or returns signed URLs.
    Returns: (resolution_probe_tuple_or_None, cdn_probe_tuple_or_None)
    """
    import os

    target_sid = os.environ.get("LATERBOX_STATUS_PROBE_SUBJECT_ID", "").strip() or (sample_subject_id or "").strip()
    if not target_sid:
        return (None, None)

    t0 = time.perf_counter()
    try:
        import api as _api

        eng = _api._get_engine()
        resolved = eng.resolve_streams_with_dub_fallback(target_sid, season=0, episode=0)
        res_lat = int((time.perf_counter() - t0) * 1000)
        streams = resolved.get("streams") if isinstance(resolved, dict) else None
        if not isinstance(streams, list) or not streams:
            return (
                (False, res_lat, "Synthetic stream resolution returned 0 usable candidates.", "empty_streams"),
                None,
            )

        res_tuple = (True, res_lat, f"Synthetic stream resolution returned {len(streams)} candidate(s) ({res_lat}ms).", None)

        # Direct CDN HEAD / Range: bytes=0-0 probes are disabled by default to avoid unnecessary
        # server-side CPU/egress overhead and upstream CDN hits. Opt in with LATERBOX_STATUS_PROBE_CDN_BYTES=1.
        probe_cdn_bytes = os.environ.get("LATERBOX_STATUS_PROBE_CDN_BYTES", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        if not probe_cdn_bytes:
            return (res_tuple, None)

        # Lightweight CDN reachability check across up to 3 top candidates (mirrors player fallback)
        import httpx

        primary_err_code: Optional[int] = None
        last_cdn_lat: Optional[int] = None
        last_err_cat: Optional[str] = None
        last_err_msg: str = "CDN reachability probe failed."
        cdn_tuple: Tuple[bool, Optional[int], str, Optional[str]] = (False, None, last_err_msg, "invalid_stream_url")

        with httpx.Client(follow_redirects=True, timeout=4.0) as client:
            for idx, cand in enumerate(streams[:3]):
                if not isinstance(cand, dict):
                    continue
                stream_url = str(cand.get("url") or "").strip()
                if not stream_url.startswith(("http://", "https://")):
                    continue
                req_headers: Dict[str, str] = {}
                raw_hdrs = cand.get("headers")
                if isinstance(raw_hdrs, dict):
                    for hk, hv in raw_hdrs.items():
                        if isinstance(hk, str) and isinstance(hv, str):
                            req_headers[hk] = hv

                t_cdn = time.perf_counter()
                try:
                    head_resp = client.head(stream_url, headers=req_headers)
                    code = int(head_resp.status_code)
                    if code in (403, 405, 501):
                        range_hdrs = {**req_headers, "Range": "bytes=0-0"}
                        with client.stream("GET", stream_url, headers=range_hdrs) as get_resp:
                            code = int(get_resp.status_code)
                    cdn_lat = int((time.perf_counter() - t_cdn) * 1000)
                    last_cdn_lat = cdn_lat
                    if code in (200, 206):
                        if idx == 0:
                            cdn_tuple = (True, cdn_lat, f"CDN playback URL reachable (HTTP {code}, {cdn_lat}ms).", None)
                        else:
                            cdn_tuple = (
                                False,
                                cdn_lat,
                                f"Primary CDN returned HTTP {primary_err_code or 'error'}; fallback CDN reachable (HTTP {code}, {cdn_lat}ms).",
                                "cdn_primary_degraded",
                            )
                        break
                    if idx == 0:
                        primary_err_code = code
                    last_err_cat = "cdn_rate_limit" if code == 429 else f"cdn_http_{code}"
                    last_err_msg = (
                        f"CDN rate-limited playback probe (HTTP 429, {cdn_lat}ms)."
                        if code == 429
                        else f"CDN playback URL returned HTTP {code} ({cdn_lat}ms)."
                    )
                    cdn_tuple = (False, cdn_lat, last_err_msg, last_err_cat)
                except Exception as cdn_exc:
                    cdn_lat = int((time.perf_counter() - t_cdn) * 1000)
                    last_cdn_lat = cdn_lat
                    cdn_tuple = (False, cdn_lat, f"CDN reachability probe error ({type(cdn_exc).__name__}).", "probe_exception")

        return (res_tuple, cdn_tuple)
    except Exception as exc:
        res_lat = int((time.perf_counter() - t0) * 1000)
        return (
            (False, res_lat, f"Synthetic stream resolution failed ({type(exc).__name__}).", "stream_resolution_failed"),
            None,
        )


def _default_search_probe() -> Tuple[bool, Optional[int], str, Optional[str]]:
    """Bounded read-only probe of upstream MovieBox search-suggest endpoint."""
    t0 = time.perf_counter()
    attempt_t0 = t0
    try:
        import api as _api

        eng = _api._get_engine()
        url = f"{_api.API_BASE}/subject/search-suggest"
        if eng._host_cooldown_remaining(url) > 0:
            return (False, int((time.perf_counter() - t0) * 1000), "Upstream search host in rate-limit cooldown (HTTP 429).", "upstream_rate_limit")
        resp = None
        for attempt in range(2):
            attempt_t0 = time.perf_counter()
            try:
                try:
                    resp = eng._http_post(
                        url,
                        headers={"User-Agent": _api.WEB_USER_AGENT, "Referer": "https://moviebox.ph/"},
                        json={"keyword": "dune", "perPage": 3},
                        timeout=PROBE_TIMEOUT_SEC,
                        retry_transient=False,
                    )
                except TypeError:
                    resp = eng._http_post(
                        url,
                        headers={"User-Agent": _api.WEB_USER_AGENT, "Referer": "https://moviebox.ph/"},
                        json={"keyword": "dune", "perPage": 3},
                        timeout=PROBE_TIMEOUT_SEC,
                    )
                break
            except Exception as exc:
                if attempt == 0 and _is_transient_connection_error(exc):
                    reset_fn = getattr(eng, "reset_http_session", None)
                    if callable(reset_fn):
                        try:
                            reset_fn()
                        except Exception:
                            pass
                    continue
                raise
        lat_ms = int((time.perf_counter() - attempt_t0) * 1000)
        code = int(getattr(resp, "status_code", 0) or 0)
        if code == 200:
            return (True, lat_ms, f"Upstream search suggest responded HTTP 200 ({lat_ms}ms).", None)
        if code == 429:
            return (False, lat_ms, "Upstream search rate-limited (HTTP 429).", "upstream_rate_limit")
        return (False, lat_ms, f"Upstream search returned HTTP {code}.", f"http_{code}")
    except Exception as exc:
        lat_ms = int((time.perf_counter() - attempt_t0) * 1000)
        return (False, lat_ms, f"Search probe error ({type(exc).__name__}).", "probe_exception")


def _default_firestore_probe() -> Tuple[bool, Optional[int], str, Optional[str]]:
    """Lightweight single-document storage connectivity & latency check (0 scans)."""
    try:
        import os

        from storage.sqlite_firestore import get_sqlite_firestore_client, is_sqlite_backend_enabled

        prefix = os.environ.get("LATERBOX_FIRESTORE_COLLECTION_PREFIX", "laterbox").strip() or "laterbox"
        if is_sqlite_backend_enabled():
            t0 = time.perf_counter()
            db = get_sqlite_firestore_client()
            db.collection(f"{prefix}_system_status_meta").document("latest").get()
            lat_ms = int((time.perf_counter() - t0) * 1000)
            return (True, lat_ms, f"Persistent SQLite WAL read succeeded ({lat_ms}ms; Remote Config on Spark).", None)

        from status_monitoring.repository import get_status_firestore_client

        db = get_status_firestore_client()
        if db is None:
            return (False, None, "Firestore client not configured in this environment.", "not_configured")
        t0 = time.perf_counter()
        db.collection(f"{prefix}_system_status_meta").document("latest").get()
        from firestore_telemetry import record_firestore_op
        record_firestore_op(repository="status_monitoring", collection="system_status_meta", op_type="point_read", count=1)
        lat_ms = int((time.perf_counter() - t0) * 1000)
        return (True, lat_ms, f"Firestore point read succeeded ({lat_ms}ms).", None)
    except Exception as exc:
        return (False, None, f"Firestore probe failed ({type(exc).__name__}).", "firestore_error")


def _finalize_service(
    *,
    service_id: str,
    raw_status: ServiceStatus,
    prev_streaks: Dict[str, int],
    checked_at_ms: int,
    latency_ms: Optional[int] = None,
    success_rate: Optional[float] = None,
    sample_count: Optional[int] = None,
    diagnostic: str = "",
    failure_category: Optional[str] = None,
    source: str = "telemetry",
    monitoring_error: bool = False,
    hard_outage: bool = False,
) -> ServiceCheckResult:
    eff_status, next_streak, dampened = apply_anti_flapping(
        raw_status,
        int(prev_streaks.get(service_id, 0) or 0),
        hard_outage=hard_outage,
    )
    diag = sanitize_diagnostic(diagnostic)
    if dampened:
        diag = sanitize_diagnostic(f"{diag} (transient failure 1/2 — awaiting confirmation)")
    return ServiceCheckResult(
        serviceId=service_id,
        status=eff_status,
        rawStatus=raw_status,
        latencyMs=latency_ms,
        successRatePercent=round(success_rate, 1) if success_rate is not None else None,
        sampleCount=sample_count,
        diagnostic=diag,
        failureCategory=failure_category,
        source=source,
        monitoringError=monitoring_error,
        dampened=dampened,
        failureStreak=next_streak,
        checkedAtMs=checked_at_ms,
    )


def run_status_check(
    *,
    prev_streaks: Optional[Dict[str, int]] = None,
    now_ms: Optional[int] = None,
    analytics_overview: Optional[Dict[str, Any]] = None,
    traffic_overview: Optional[Dict[str, Any]] = None,
    maintenance_state: Optional[Tuple[bool, str]] = None,
    firestore_telemetry_snapshot: Optional[Dict[str, Any]] = None,
    ei_sync_state: Optional[Dict[str, Any]] = None,
    gateway_metrics: Optional[Dict[str, Any]] = None,
    catalogue_probe_fn: Optional[Callable[[], Any]] = None,
    search_probe_fn: Optional[Callable[[], Tuple[bool, Optional[int], str, Optional[str]]]] = None,
    firestore_probe_fn: Optional[Callable[[], Tuple[bool, Optional[int], str, Optional[str]]]] = None,
    stream_probe_fn: Optional[
        Callable[
            [Optional[str]],
            Tuple[
                Optional[Tuple[bool, Optional[int], str, Optional[str]]],
                Optional[Tuple[bool, Optional[int], str, Optional[str]]],
            ],
        ]
    ] = None,
    auth_ready_fn: Optional[Callable[[], Tuple[bool, str]]] = None,
) -> StatusCheckRun:
    """
    Executes all real Laterbox service checks and returns a complete StatusCheckRun.
    All external dependencies are injectable for deterministic unit testing.
    """
    cur_ms = now_ms if now_ms is not None else _utc_now_ms()
    streaks = dict(prev_streaks or {})

    # 1. Resolve maintenance state (non-blocking / cached)
    maint_active = False
    maint_mode = "none"
    if maintenance_state is not None:
        maint_active, maint_mode = maintenance_state
    else:
        try:
            from config import service as config_service

            maint = config_service.get_active_maintenance_if_configured()
            if maint is not None and maint.enabled and maint.mode != "none":
                maint_active = True
                maint_mode = str(maint.mode)
        except Exception:
            pass

    # 2. Load recent 2h rolling telemetry window (reads only 1-2 daily docs, reflects fixes fast)
    if analytics_overview is None:
        try:
            from analytics.repository import get_analytics_repository

            repo = get_analytics_repository()
            recent_fn = getattr(repo, "get_recent_telemetry_window", None)
            if callable(recent_fn):
                analytics_overview = recent_fn(hours=2)
            else:
                analytics_overview = repo.get_overview(range_key="24h")
        except Exception as exc:
            logger.debug("Status checker could not read analytics telemetry: %s", type(exc).__name__)
            analytics_overview = None

    window_label = (
        f"{int(analytics_overview['windowHours'])}h"
        if isinstance(analytics_overview, dict) and analytics_overview.get("windowHours")
        else "24h"
    )

    err_map = _extract_error_map(analytics_overview)
    perf_map = _extract_perf_map(analytics_overview)
    feat_map = _extract_feature_map(analytics_overview)
    kpis = (analytics_overview or {}).get("kpis") or {}
    total_events = int(kpis.get("totalEvents", 0) or 0)

    # 2b. Optional backend HTTP traffic overview (avoids reading local SQLite in unit tests injecting mocks)
    if traffic_overview is None and catalogue_probe_fn is None:
        try:
            from traffic.store import get_traffic_store

            traffic_overview = get_traffic_store().get_overview(range_key="1h")
        except Exception:
            traffic_overview = None

    # 3. Load Firestore telemetry snapshot
    if firestore_telemetry_snapshot is None:
        try:
            from firestore_telemetry import get_firestore_telemetry_snapshot

            firestore_telemetry_snapshot = get_firestore_telemetry_snapshot()
        except Exception:
            firestore_telemetry_snapshot = {}

    results: Dict[str, ServiceCheckResult] = {}

    # --- Service 1: Core API ---
    http_errs = err_map.get("api_http_error", 0)
    net_timeouts = err_map.get("network_timeout", 0)
    tr_summary = (traffic_overview or {}).get("summary") if isinstance(traffic_overview, dict) else None
    tr_storage = (traffic_overview or {}).get("storageMode") if isinstance(traffic_overview, dict) else None
    tr_total = int(tr_summary.get("totalRequests", 0) or 0) if isinstance(tr_summary, dict) else 0
    tr_5xx = int(tr_summary.get("serverErrorRequests", 0) or 0) if isinstance(tr_summary, dict) else 0
    tr_services = (traffic_overview or {}).get("services") if isinstance(traffic_overview, dict) else None
    tr_avg_lat: Optional[int] = None
    if isinstance(tr_services, list) and tr_total > 0:
        w_sum = 0.0
        w_cnt = 0
        for s in tr_services:
            if isinstance(s, dict) and s.get("avgLatencyMs") is not None and int(s.get("requests", 0) or 0) > 0:
                cnt = int(s["requests"])
                w_sum += float(s["avgLatencyMs"]) * cnt
                w_cnt += cnt
        if w_cnt > 0:
            tr_avg_lat = int(round(w_sum / w_cnt))

    if maint_active and maint_mode == "full":
        results["core_api"] = _finalize_service(
            service_id="core_api",
            raw_status="maintenance",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=tr_avg_lat,
            diagnostic="Full maintenance mode is currently active.",
            source="maintenance_config",
        )
    elif tr_total >= 10 and tr_storage != "remote_unavailable":
        tr_5xx_rate = (tr_5xx / tr_total) * 100.0
        partial_note = " Partial maintenance mode is active." if (maint_active and maint_mode == "partial") else ""
        if tr_5xx >= 5 and tr_5xx_rate >= 30.0:
            raw_api: ServiceStatus = "outage"
            diag_api = f"Elevated backend HTTP 5xx rate: {tr_5xx}/{tr_total} ({tr_5xx_rate:.1f}% in last 1h).{partial_note}"
            fcat_api: Optional[str] = "api_http_5xx"
        elif tr_5xx >= 2 and tr_5xx_rate >= 10.0:
            raw_api = "degraded"
            diag_api = f"Moderate backend HTTP 5xx rate: {tr_5xx}/{tr_total} ({tr_5xx_rate:.1f}% in last 1h).{partial_note}"
            fcat_api = "api_http_5xx"
        else:
            raw_api = "operational"
            diag_api = f"API runtime healthy; server 5xx rate {tr_5xx_rate:.1f}% ({tr_5xx}/{tr_total} in last 1h).{partial_note}"
            fcat_api = None
        results["core_api"] = _finalize_service(
            service_id="core_api",
            raw_status=raw_api,
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=tr_avg_lat,
            success_rate=100.0 - tr_5xx_rate,
            sample_count=tr_total,
            diagnostic=diag_api,
            failure_category=fcat_api,
            source="traffic_metrics",
        )
    else:
        partial_note = " Partial maintenance mode is active." if (maint_active and maint_mode == "partial") else ""
        http_err_rate = (http_errs / total_events * 100.0) if total_events >= 20 else None
        timeout_rate = (net_timeouts / total_events * 100.0) if total_events >= 20 else None
        if http_err_rate is not None and http_errs >= 10 and http_err_rate >= 30.0:
            raw_api = "outage"
            diag_api = f"Elevated backend HTTP error rate: {http_errs}/{total_events} ({http_err_rate:.1f}% in {window_label}).{partial_note}"
            fcat_api = "api_http_error"
        elif http_err_rate is not None and http_errs >= 5 and http_err_rate >= 12.0:
            raw_api = "degraded"
            diag_api = f"Moderate backend HTTP error rate: {http_errs}/{total_events} ({http_err_rate:.1f}% in {window_label}).{partial_note}"
            fcat_api = "api_http_error"
        elif timeout_rate is not None and net_timeouts >= 25 and timeout_rate >= 45.0:
            raw_api = "degraded"
            diag_api = (
                f"API runtime healthy ({http_errs} HTTP errors), but elevated client network timeouts "
                f"({net_timeouts}/{total_events}, {timeout_rate:.1f}% in {window_label} — may include offline devices).{partial_note}"
            )
            fcat_api = "network_timeout"
        else:
            raw_api = "operational"
            if http_err_rate is not None:
                t_note = f"; {net_timeouts} client timeouts" if net_timeouts > 0 else ""
                diag_api = f"API runtime healthy; backend HTTP error rate {http_err_rate:.1f}% ({http_errs}/{total_events} in {window_label}{t_note}).{partial_note}"
            else:
                diag_api = f"API runtime healthy (low telemetry volume in last {window_label}).{partial_note}"
            fcat_api = None
        results["core_api"] = _finalize_service(
            service_id="core_api",
            raw_status=raw_api,
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=tr_avg_lat,
            success_rate=(100.0 - http_err_rate) if http_err_rate is not None else None,
            sample_count=total_events or None,
            diagnostic=diag_api,
            failure_category=fcat_api,
            source="runtime_and_telemetry",
        )

    # --- Service 2: Catalogue Service ---
    cat_probe = catalogue_probe_fn or _default_catalogue_probe
    cat_res = cat_probe()
    if len(cat_res) == 5:
        cat_ok, cat_lat, cat_msg, cat_err, sample_movie_sid = cat_res
    else:
        cat_ok, cat_lat, cat_msg, cat_err = cat_res
        sample_movie_sid = None
    cat_meta_errs = err_map.get("metadata_fetch_error", 0)
    cat_perf = perf_map.get("catalogue_load_ms")
    cat_p95 = cat_perf.get("p95Ms") if isinstance(cat_perf, dict) else None
    cat_p95_samples = int(cat_perf.get("count", 0) or 0) if isinstance(cat_perf, dict) else 0
    if not cat_ok:
        is_mon_err = cat_err == "probe_exception"
        raw_cat: ServiceStatus = "degraded" if cat_err == "upstream_rate_limit" else "outage"
        results["catalogue"] = _finalize_service(
            service_id="catalogue",
            raw_status=raw_cat,
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=cat_lat,
            diagnostic=cat_msg,
            failure_category=cat_err,
            source="monitor_error" if is_mon_err else "synthetic_probe",
            monitoring_error=is_mon_err,
        )
    elif (cat_lat is not None and cat_lat > CATALOGUE_DEGRADED_LATENCY_MS) or (
        cat_p95 is not None and cat_p95_samples >= 10 and int(cat_p95) > 8000
    ) or (total_events >= 20 and cat_meta_errs / total_events >= 0.15):
        cat_probe_high_lat = cat_lat is not None and cat_lat > CATALOGUE_DEGRADED_LATENCY_MS
        cat_client_high_lat = cat_p95 is not None and cat_p95_samples >= 10 and int(cat_p95) > 8000
        cat_is_high_lat = cat_probe_high_lat or cat_client_high_lat
        if cat_probe_high_lat:
            cat_reason = f"Elevated probe latency ({int(cat_lat)}ms > {CATALOGUE_DEGRADED_LATENCY_MS}ms)."
        elif cat_client_high_lat:
            cat_reason = (
                f"Elevated client catalogue load latency (p95 ~{int(cat_p95)}ms across "
                f"{cat_p95_samples} samples in {window_label})."
            )
        else:
            cat_reason = f"Elevated metadata errors ({cat_meta_errs} in {window_label})."
        results["catalogue"] = _finalize_service(
            service_id="catalogue",
            raw_status="degraded",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=cat_lat,
            diagnostic=f"{cat_msg} {cat_reason}",
            failure_category="high_latency" if cat_is_high_lat else "metadata_fetch_error",
            source="synthetic_probe",
        )
    else:
        results["catalogue"] = _finalize_service(
            service_id="catalogue",
            raw_status="operational",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=cat_lat,
            diagnostic=cat_msg,
            source="synthetic_probe",
        )

    # --- Service 3: Search ---
    srch_probe = search_probe_fn or _default_search_probe
    srch_ok, srch_lat, srch_msg, srch_err = srch_probe()
    if not srch_ok:
        is_mon_err = srch_err == "probe_exception"
        raw_srch: ServiceStatus = "degraded" if srch_err == "upstream_rate_limit" else "outage"
        results["search"] = _finalize_service(
            service_id="search",
            raw_status=raw_srch,
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=srch_lat,
            diagnostic=srch_msg,
            failure_category=srch_err,
            source="monitor_error" if is_mon_err else "synthetic_probe",
            monitoring_error=is_mon_err,
        )
    elif srch_lat is not None and srch_lat > DEGRADED_LATENCY_MS:
        results["search"] = _finalize_service(
            service_id="search",
            raw_status="degraded",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=srch_lat,
            diagnostic=f"{srch_msg} Latency above {DEGRADED_LATENCY_MS}ms threshold.",
            failure_category="high_latency",
            source="synthetic_probe",
        )
    else:
        results["search"] = _finalize_service(
            service_id="search",
            raw_status="operational",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=srch_lat,
            diagnostic=srch_msg,
            source="synthetic_probe",
        )

    # --- Service 4 & 5: Streaming (Resolution) & Streaming (Playback Delivery) ---
    # Strictly independent from /health! Combines optional synthetic stream/CDN probe with real client telemetry.
    if stream_probe_fn is not None:
        syn_res, syn_cdn = stream_probe_fn(sample_movie_sid)
    elif catalogue_probe_fn is None:
        # Only run live upstream stream probe in real runs (not when unit tests inject synthetic catalogue mocks without stream_probe_fn)
        syn_res, syn_cdn = _default_stream_and_cdn_probe(sample_movie_sid)
    else:
        syn_res, syn_cdn = (None, None)

    sr_errs = err_map.get("stream_resolution_failed", 0)
    sr_perf = perf_map.get("stream_resolve_ms")
    sr_samples = int(sr_perf.get("count", 0) or 0) if isinstance(sr_perf, dict) else 0
    sr_avg_ms = int(sr_perf.get("avgMs", 0)) if isinstance(sr_perf, dict) and sr_perf.get("avgMs") is not None else None
    sr_total = sr_samples + sr_errs

    if sr_total > 0 and sr_errs >= 3 and (sr_errs / sr_total) >= 0.40:
        sr_fail_rate = (sr_errs / sr_total) * 100.0
        results["streaming_resolution"] = _finalize_service(
            service_id="streaming_resolution",
            raw_status="outage",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=sr_avg_ms,
            success_rate=100.0 - sr_fail_rate,
            sample_count=sr_total,
            diagnostic=f"High stream-resolution failure rate: {sr_errs}/{sr_total} failed ({sr_fail_rate:.1f}%).",
            failure_category="stream_resolution_failed",
            source="telemetry",
            hard_outage=(sr_fail_rate >= 70.0 and sr_errs >= 5),
        )
    elif syn_res is not None and not syn_res[0]:
        results["streaming_resolution"] = _finalize_service(
            service_id="streaming_resolution",
            raw_status="outage",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=syn_res[1],
            diagnostic=syn_res[2],
            failure_category=syn_res[3],
            source="synthetic_probe",
        )
    elif sr_total > 0 and ((sr_errs >= 2 and (sr_errs / sr_total) >= 0.15) or (sr_errs >= 1 and (sr_errs / sr_total) >= 0.50)):
        sr_fail_rate = (sr_errs / sr_total) * 100.0
        results["streaming_resolution"] = _finalize_service(
            service_id="streaming_resolution",
            raw_status="degraded",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=sr_avg_ms,
            success_rate=100.0 - sr_fail_rate,
            sample_count=sr_total,
            diagnostic=f"Elevated stream-resolution failures: {sr_errs}/{sr_total} ({sr_fail_rate:.1f}%).",
            failure_category="stream_resolution_failed",
            source="telemetry",
        )
    elif sr_samples >= 5 and sr_avg_ms is not None and sr_avg_ms > 5000:
        results["streaming_resolution"] = _finalize_service(
            service_id="streaming_resolution",
            raw_status="degraded",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=sr_avg_ms,
            success_rate=100.0 - (sr_errs / sr_total * 100.0),
            sample_count=sr_total,
            diagnostic=f"Slow stream resolution (avg {sr_avg_ms}ms across {sr_samples} samples).",
            failure_category="high_latency",
            source="telemetry",
        )
    elif syn_res is not None and syn_res[0]:
        sr_lat_eff = sr_avg_ms if sr_avg_ms is not None else syn_res[1]
        sr_sr = (100.0 - (sr_errs / sr_total * 100.0)) if sr_total > 0 else None
        if sr_total > 0 and sr_sr is not None:
            client_note = (
                f" Client telemetry: {sr_sr:.1f}% success across {sr_total} attempts (avg {sr_avg_ms}ms)."
                if sr_avg_ms is not None
                else f" Client telemetry: {sr_sr:.1f}% success across {sr_total} attempts."
            )
            sr_diag = f"{syn_res[2]}{client_note}"
        else:
            sr_diag = syn_res[2]
        results["streaming_resolution"] = _finalize_service(
            service_id="streaming_resolution",
            raw_status="degraded" if (syn_res[1] is not None and syn_res[1] > 5000) else "operational",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=sr_lat_eff,
            success_rate=sr_sr,
            sample_count=sr_total or 1,
            diagnostic=sr_diag,
            source="synthetic_and_telemetry" if sr_total > 0 else "synthetic_probe",
        )
    elif sr_total > 0:
        sr_success_rate = 100.0 - (sr_errs / sr_total * 100.0)
        results["streaming_resolution"] = _finalize_service(
            service_id="streaming_resolution",
            raw_status="operational",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=sr_avg_ms,
            success_rate=sr_success_rate,
            sample_count=sr_total,
            diagnostic=f"Stream resolution healthy ({sr_success_rate:.1f}% success across {sr_total} observed attempts).",
            source="telemetry",
        )
    else:
        results["streaming_resolution"] = _finalize_service(
            service_id="streaming_resolution",
            raw_status="unknown",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            diagnostic=f"No stream-resolution telemetry reported in the last {window_label}; API health does not confirm stream resolution.",
            source="telemetry",
        )

    # --- Service 5: Streaming (Playback Delivery) ---
    # Combines client playback telemetry with synthetic CDN HEAD/range reachability. NEVER fabricates green!
    pb_errs = err_map.get("playback_error", 0)
    pb_perf = perf_map.get("player_first_frame_ms")
    pb_starts = int(pb_perf.get("count", 0) or 0) if isinstance(pb_perf, dict) else 0
    pb_avg_ms = int(pb_perf.get("avgMs", 0)) if isinstance(pb_perf, dict) and pb_perf.get("avgMs") is not None else None
    pb_total = pb_starts + pb_errs

    if pb_total > 0 and pb_errs >= 3 and (pb_errs / pb_total) >= 0.40:
        pb_fail_rate = (pb_errs / pb_total) * 100.0
        results["streaming_playback"] = _finalize_service(
            service_id="streaming_playback",
            raw_status="outage",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=pb_avg_ms,
            success_rate=100.0 - pb_fail_rate,
            sample_count=pb_total,
            diagnostic=f"Playback delivery failing: {pb_errs} playback errors vs {pb_starts} successful starts ({pb_fail_rate:.1f}% failure).",
            failure_category="playback_error",
            source="telemetry",
            hard_outage=(pb_fail_rate >= 70.0 and pb_errs >= 5),
        )
    elif syn_cdn is not None and not syn_cdn[0]:
        is_mon_err = syn_cdn[3] == "probe_exception"
        raw_cdn: ServiceStatus = (
            "degraded" if syn_cdn[3] in ("cdn_rate_limit", "cdn_primary_degraded") else "outage"
        )
        results["streaming_playback"] = _finalize_service(
            service_id="streaming_playback",
            raw_status=raw_cdn,
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=syn_cdn[1],
            diagnostic=syn_cdn[2],
            failure_category=syn_cdn[3],
            source="monitor_error" if is_mon_err else "synthetic_cdn_probe",
            monitoring_error=is_mon_err,
        )
    elif pb_total > 0 and ((pb_errs >= 2 and (pb_errs / pb_total) >= 0.15) or (pb_errs >= 1 and (pb_errs / pb_total) >= 0.50)):
        pb_fail_rate = (pb_errs / pb_total) * 100.0
        results["streaming_playback"] = _finalize_service(
            service_id="streaming_playback",
            raw_status="degraded",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=pb_avg_ms,
            success_rate=100.0 - pb_fail_rate,
            sample_count=pb_total,
            diagnostic=f"Intermittent playback failures: {pb_errs} errors across {pb_total} playback events ({pb_fail_rate:.1f}%).",
            failure_category="playback_error",
            source="telemetry",
        )
    elif pb_starts >= 5 and pb_avg_ms is not None and pb_avg_ms > 8000:
        results["streaming_playback"] = _finalize_service(
            service_id="streaming_playback",
            raw_status="degraded",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=pb_avg_ms,
            success_rate=100.0 - (pb_errs / pb_total * 100.0),
            sample_count=pb_total,
            diagnostic=f"Slow playback startup (avg first frame {pb_avg_ms}ms across {pb_starts} starts).",
            failure_category="high_latency",
            source="telemetry",
        )
    elif syn_cdn is not None and syn_cdn[0]:
        pb_sr = (100.0 - (pb_errs / pb_total * 100.0)) if pb_total > 0 else None
        client_note = (
            f" Client playback: {pb_starts} starts, {pb_errs} errors."
            if pb_total > 0
            else " No recent client playback telemetry."
        )
        results["streaming_playback"] = _finalize_service(
            service_id="streaming_playback",
            raw_status="operational",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=pb_avg_ms if pb_avg_ms is not None else syn_cdn[1],
            success_rate=pb_sr,
            sample_count=pb_total or 1,
            diagnostic=f"{syn_cdn[2]}{client_note}",
            source="synthetic_cdn_and_telemetry" if pb_total > 0 else "synthetic_cdn_probe",
        )
    elif pb_total > 0:
        pb_success_rate = 100.0 - (pb_errs / pb_total * 100.0)
        results["streaming_playback"] = _finalize_service(
            service_id="streaming_playback",
            raw_status="operational",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=pb_avg_ms,
            success_rate=pb_success_rate,
            sample_count=pb_total,
            diagnostic=f"Playback telemetry healthy ({pb_starts} starts, {pb_errs} errors; {pb_success_rate:.1f}% success).",
            source="telemetry",
        )
    else:
        results["streaming_playback"] = _finalize_service(
            service_id="streaming_playback",
            raw_status="unknown",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            diagnostic=f"Unverified — no recent playback telemetry (player_first_frame_ms or playback_error) in the last {window_label}.",
            source="telemetry",
        )

    # --- Service 6: Download Service ---
    dl_errs = err_map.get("download_error", 0)
    social_dl_errs = err_map.get("social_download_error", 0)
    retry_dl_errs = err_map.get("download_retry_error", 0)
    dl_uses = feat_map.get("media_download", 0)
    dl_total = max(dl_uses, dl_errs)
    extra_notes: List[str] = []
    if social_dl_errs > 0:
        extra_notes.append(f"{social_dl_errs} social-link")
    if retry_dl_errs > 0:
        extra_notes.append(f"{retry_dl_errs} retry")
    extra_suffix = f" (excluding {', '.join(extra_notes)} errors)" if extra_notes else ""
    if dl_total == 0:
        diag_empty = (
            f"No primary download telemetry in the last {window_label}"
            + (f" ({', '.join(extra_notes)} errors isolated)." if extra_notes else ".")
        )
        results["downloads"] = _finalize_service(
            service_id="downloads",
            raw_status="unknown",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            diagnostic=diag_empty,
            source="telemetry",
        )
    else:
        dl_fail_rate = (dl_errs / dl_total) * 100.0
        dl_success = 100.0 - dl_fail_rate
        # Detect legacy-client retry/batch amplification (e.g. 27 errors from only 7 starts):
        # dampen to degraded instead of false global outage when start volume is low.
        retry_amplified = dl_uses > 0 and dl_uses < 10 and dl_errs > (dl_uses * 2)
        if dl_errs >= 3 and dl_fail_rate >= 40.0 and not retry_amplified:
            raw_dl: ServiceStatus = "outage"
            diag_dl = f"Download failure spike: {dl_errs}/{dl_total} failed ({dl_fail_rate:.1f}%){extra_suffix}."
            fcat_dl: Optional[str] = "download_error"
        elif retry_amplified:
            raw_dl = "degraded"
            diag_dl = (
                f"Elevated download errors (retry/batch amplified: {dl_errs} errors across {dl_uses} starts)"
                f"{extra_suffix}."
            )
            fcat_dl = "download_error"
        elif (dl_errs >= 2 and dl_fail_rate >= 15.0) or (dl_errs >= 1 and dl_fail_rate >= 40.0):
            raw_dl = "degraded"
            diag_dl = f"Elevated download errors: {dl_errs}/{dl_total} ({dl_fail_rate:.1f}%){extra_suffix}."
            fcat_dl = "download_error"
        else:
            raw_dl = "operational"
            diag_dl = f"Download telemetry healthy ({dl_success:.1f}% success across {dl_total} events){extra_suffix}."
            fcat_dl = None
        results["downloads"] = _finalize_service(
            service_id="downloads",
            raw_status=raw_dl,
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            success_rate=dl_success,
            sample_count=dl_total,
            diagnostic=diag_dl,
            failure_category=fcat_dl,
            source="telemetry",
        )

    # --- Service 7: Authentication & Sessions ---
    if auth_ready_fn is not None:
        auth_ok, auth_msg = auth_ready_fn()
    else:
        try:
            from config import auth as config_auth

            auth_ok = config_auth.get_firebase_app() is not None
            auth_msg = (
                "Firebase Admin authentication ready; session tracking operational."
                if auth_ok
                else "Firebase Admin auth unavailable in this runtime."
            )
        except Exception as exc:
            auth_ok = False
            auth_msg = f"Auth check failed ({type(exc).__name__})."
    live_sess = kpis.get("liveActiveSessions")
    if not auth_ok:
        results["auth_sessions"] = _finalize_service(
            service_id="auth_sessions",
            raw_status="outage",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            diagnostic=auth_msg,
            failure_category="auth_unavailable",
            source="runtime_check",
            hard_outage=True,
        )
    else:
        sess_note = f" Live active sessions: {live_sess}." if live_sess is not None else ""
        results["auth_sessions"] = _finalize_service(
            service_id="auth_sessions",
            raw_status="operational",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            diagnostic=f"{auth_msg}{sess_note}",
            source="runtime_and_telemetry",
        )

    # --- Service 8: Firebase / Firestore ---
    fs_probe = firestore_probe_fn or _default_firestore_probe
    fs_ok, fs_lat, fs_msg, fs_err = fs_probe()
    fs_snap = firestore_telemetry_snapshot or {}
    quota_breaker = bool(fs_snap.get("quotaBreakerActive", False))
    if "recentQuotaErrors" in fs_snap:
        quota_errors = int(fs_snap.get("recentQuotaErrors") or 0)
    else:
        quota_errors = int((fs_snap.get("totals") or {}).get("quotaErrors", 0) or 0)
    if quota_breaker:
        from storage.sqlite_firestore import is_sqlite_backend_enabled

        if is_sqlite_backend_enabled():
            results["firestore"] = _finalize_service(
                service_id="firestore",
                raw_status="degraded",
                prev_streaks=streaks,
                checked_at_ms=cur_ms,
                latency_ms=fs_lat,
                diagnostic=(
                    f"Firestore Spark quota reached ({quota_errors} quota errors); "
                    "primary stores are running on SQLite WAL and Remote Config is serving cached fallback."
                ),
                failure_category="firestore_quota_exceeded",
                source="firestore_telemetry",
                hard_outage=False,
            )
        else:
            results["firestore"] = _finalize_service(
                service_id="firestore",
                raw_status="outage",
                prev_streaks=streaks,
                checked_at_ms=cur_ms,
                latency_ms=fs_lat,
                diagnostic=f"Firestore quota circuit breaker active ({quota_errors} quota errors).",
                failure_category="firestore_quota_exceeded",
                source="firestore_telemetry",
                hard_outage=True,
            )
    elif not fs_ok:
        if fs_err == "not_configured":
            raw_fs: ServiceStatus = "unknown"
            hard_fs = False
        else:
            raw_fs = "outage"
            hard_fs = False
        results["firestore"] = _finalize_service(
            service_id="firestore",
            raw_status=raw_fs,
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=fs_lat,
            diagnostic=fs_msg,
            failure_category=fs_err,
            source="synthetic_probe",
            hard_outage=hard_fs,
        )
    elif (fs_lat is not None and fs_lat > FIRESTORE_DEGRADED_LATENCY_MS) or quota_errors > 0:
        if quota_errors > 0 and (fs_lat is not None and fs_lat > FIRESTORE_DEGRADED_LATENCY_MS):
            fs_diag = f"{fs_msg} Elevated latency ({fs_lat}ms) and quota errors ({quota_errors})."
            fs_cat = "firestore_latency_or_quota"
        elif quota_errors > 0:
            fs_diag = f"{fs_msg} Quota errors observed: {quota_errors}."
            fs_cat = "firestore_quota_exceeded"
        else:
            fs_diag = f"{fs_msg} Elevated Firestore latency ({fs_lat}ms > {FIRESTORE_DEGRADED_LATENCY_MS}ms threshold)."
            fs_cat = "firestore_latency"
        results["firestore"] = _finalize_service(
            service_id="firestore",
            raw_status="degraded",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=fs_lat,
            diagnostic=fs_diag,
            failure_category=fs_cat,
            source="synthetic_probe",
        )
    else:
        results["firestore"] = _finalize_service(
            service_id="firestore",
            raw_status="operational",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=fs_lat,
            diagnostic=fs_msg,
            source="synthetic_probe",
        )

    # --- Service 9: Experience Intelligence & AI (zero billable Gemini calls) ---
    if ei_sync_state is None:
        try:
            from ei.v3_repository import get_ei_v3_repository

            sync_obj = get_ei_v3_repository().get_catalog_sync_state()
            ei_sync_state = sync_obj.model_dump() if hasattr(sync_obj, "model_dump") else {}
        except Exception:
            ei_sync_state = {}
    if gateway_metrics is None:
        try:
            from gateway import get_model_gateway

            gateway_metrics = get_model_gateway().get_metrics_snapshot()
        except Exception:
            gateway_metrics = {}

    ai_errs = err_map.get("ai_request_failed", 0)
    ai_uses = feat_map.get("assistant_chat", 0) + feat_map.get("assistant_action", 0)
    ai_total = max(ai_uses, ai_errs)
    ai_perf = perf_map.get("ai_first_token_ms")
    ai_lat = int(ai_perf.get("avgMs", 0)) if isinstance(ai_perf, dict) and ai_perf.get("avgMs") is not None else None
    gw_paused = bool((gateway_metrics or {}).get("globalPaused", False))
    project_quota_cooldown = float((gateway_metrics or {}).get("projectQuotaCooldownSec") or 0.0)
    raw_open_circuits = (gateway_metrics or {}).get("openCircuits")
    if isinstance(raw_open_circuits, dict):
        open_breakers = [str(k) for k, v in raw_open_circuits.items() if float(v or 0.0) > 0]
    else:
        open_breakers = [
            str(k)
            for k, v in ((gateway_metrics or {}).get("circuitBreakers") or {}).items()
            if isinstance(v, dict) and v.get("open")
        ]
    last_sync_status = str(
        (ei_sync_state or {}).get("status")
        or (ei_sync_state or {}).get("lastStatus")
        or ""
    ).upper()
    last_sync_at = int(
        (ei_sync_state or {}).get("lastSuccessfulSyncAtMs")
        or (ei_sync_state or {}).get("lastCompletedAtMs")
        or 0
    )
    sync_age_hours = ((cur_ms - last_sync_at) / 3_600_000.0) if last_sync_at > 0 else None

    if gw_paused:
        results["ei_ai"] = _finalize_service(
            service_id="ei_ai",
            raw_status="maintenance",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            diagnostic="AI & Model Gateway is intentionally paused via Control Centre.",
            source="gateway_policy",
        )
    elif open_breakers or project_quota_cooldown > 0:
        detail = (
            f"Model Gateway circuit breaker open ({len(open_breakers)} route(s))."
            if open_breakers
            else f"Model Gateway shared quota cooldown active ({project_quota_cooldown:.0f}s remaining)."
        )
        results["ei_ai"] = _finalize_service(
            service_id="ei_ai",
            raw_status="degraded",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=ai_lat,
            diagnostic=detail,
            failure_category="gateway_circuit_open" if open_breakers else "gateway_quota_cooldown",
            source="gateway_metrics",
        )
    elif last_sync_status == "FAILED":
        results["ei_ai"] = _finalize_service(
            service_id="ei_ai",
            raw_status="degraded",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=ai_lat,
            diagnostic="Latest EI 3.0 catalogue sync failed.",
            failure_category="catalog_sync_failed",
            source="ei_sync_state",
        )
    elif ai_errs >= 3 and ai_total > 0 and (ai_errs / ai_total) >= 0.35:
        fail_pct = (ai_errs / ai_total) * 100.0
        results["ei_ai"] = _finalize_service(
            service_id="ei_ai",
            raw_status="degraded",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=ai_lat,
            success_rate=100.0 - fail_pct,
            sample_count=ai_total,
            diagnostic=f"Elevated assistant failure rate ({ai_errs}/{ai_total}, {fail_pct:.1f}%).",
            failure_category="ai_request_failed",
            source="telemetry",
        )
    else:
        sync_note = (
            f" Catalogue synced {sync_age_hours:.1f}h ago."
            if sync_age_hours is not None
            else " No recent catalogue sync recorded."
        )
        results["ei_ai"] = _finalize_service(
            service_id="ei_ai",
            raw_status="operational",
            prev_streaks=streaks,
            checked_at_ms=cur_ms,
            latency_ms=ai_lat,
            success_rate=(100.0 - (ai_errs / ai_total * 100.0)) if ai_total > 0 else None,
            sample_count=ai_total or None,
            diagnostic=f"EI & Model Gateway healthy (passive check, 0 AI calls).{sync_note}",
            source="gateway_and_ei_state",
        )

    overall = compute_overall_platform_status(
        {sid: res.status for sid, res in results.items()},
        maintenance_active=maint_active,
        maintenance_mode=maint_mode,
    )

    return StatusCheckRun(
        checkedAtMs=cur_ms,
        checkedAtIso=_iso_from_ms(cur_ms),
        overallStatus=overall,
        maintenanceActive=maint_active,
        maintenanceMode=maint_mode,
        services=results,
    )
