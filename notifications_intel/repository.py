"""Privacy-safe Notification Intelligence aggregate storage and Control Centre overview queries."""

from __future__ import annotations

import copy
import logging
import os
import threading
import time
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Protocol, Tuple

from config.auth import get_firebase_app
from firestore_telemetry import record_firestore_op
from notifications_intel.models import (
    ALLOWED_NOTIFICATION_DOMAINS,
    RETENTION_DAYS,
    NotificationEventInput,
    NotificationsRange,
)

logger = logging.getLogger("laterbox_notifications_repo")

_SDK_SENTINEL = object()
_fb_firestore_mod: Any = _SDK_SENTINEL
_fb_firestore_lock = threading.Lock()

MAX_FUTURE_SKEW_MS = 5 * 60 * 1000
RETENTION_WINDOW_MS = RETENTION_DAYS * 24 * 60 * 60 * 1000

DOMAIN_LABELS = {
    "movies_tv": "Movies & TV",
    "inbox": "Inbox & Links",
    "collections": "Collections",
    "downloads": "Downloads",
    "reminders": "Reminders",
    "system": "System & Alerts",
}

SUPPRESSION_GROUP_ORDER = (
    ("policy_suppression", "Policy & anti-fatigue"),
    ("preference_or_flag", "User toggles & flags"),
    ("timing_deferral", "Timing deferrals"),
    ("delivery_blocker", "Device / OS blockers"),
    ("other", "Other"),
)

_SUPPRESSION_REASON_TO_GROUP: Dict[str, str] = {
    "quiet_hours": "policy_suppression",
    "daily_cap": "policy_suppression",
    "category_daily_cap": "policy_suppression",
    "spacing_cooldown": "policy_suppression",
    "category_spacing_cooldown": "policy_suppression",
    "global_anti_burst": "policy_suppression",
    "entity_cooldown": "policy_suppression",
    "fatigue_cap": "policy_suppression",
    "low_relevance": "policy_suppression",
    "already_completed": "policy_suppression",
    "muted_or_hidden": "policy_suppression",
    "duplicate_recent": "policy_suppression",
    "stale_candidate": "policy_suppression",
    "candidate_expired": "policy_suppression",
    "user_toggle_disabled": "preference_or_flag",
    "feature_disabled": "preference_or_flag",
    "admin_disabled": "preference_or_flag",
    "global_paused": "preference_or_flag",
    "domain_disabled": "preference_or_flag",
    "timing_deferred": "timing_deferral",
    "os_permission_denied": "delivery_blocker",
    "permission_denied": "delivery_blocker",
    "channel_disabled": "delivery_blocker",
    "missing_push_token": "delivery_blocker",
    "unspecified": "other",
    "none": "other",
}


def _build_suppression_groups(suppression_breakdown: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    group_counts: Dict[str, int] = {}
    for entry in suppression_breakdown:
        reason = str(entry.get("reason", "unspecified"))
        cnt = int(entry.get("count", 0) or 0)
        if cnt <= 0:
            continue
        gid = _SUPPRESSION_REASON_TO_GROUP.get(reason, "other")
        grouped.setdefault(gid, []).append({"reason": reason, "count": cnt})
        group_counts[gid] = group_counts.get(gid, 0) + cnt
    labels = dict(SUPPRESSION_GROUP_ORDER)
    out = [
        {
            "group": gid,
            "label": labels.get(gid, gid.replace("_", " ").title()),
            "count": group_counts[gid],
            "reasons": grouped[gid],
        }
        for gid, _ in SUPPRESSION_GROUP_ORDER
        if group_counts.get(gid, 0) > 0
    ]
    out.sort(key=lambda item: -item["count"])
    return out


def _get_fb_firestore() -> Any:
    global _fb_firestore_mod
    if _fb_firestore_mod is not _SDK_SENTINEL:
        return _fb_firestore_mod
    with _fb_firestore_lock:
        if _fb_firestore_mod is _SDK_SENTINEL:
            try:
                from firebase_admin import firestore as fb_firestore

                _fb_firestore_mod = fb_firestore
            except Exception:  # pragma: no cover
                _fb_firestore_mod = None
    return _fb_firestore_mod


def _utc_now_ms() -> int:
    return int(time.time() * 1000)


def _normalize_event_ts(ts_ms: int, current_ms: int) -> Optional[int]:
    if ts_ms < (current_ms - RETENTION_WINDOW_MS):
        return None
    if ts_ms > (current_ms + MAX_FUTURE_SKEW_MS):
        return current_ms
    return ts_ms


def _day_key(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def _range_days_count(range_key: NotificationsRange) -> int:
    if range_key == "24h":
        return 1
    if range_key == "4d":
        return 4
    if range_key == "7d":
        return 7
    return 30


def _new_day_bucket() -> Dict[str, Any]:
    return {
        "eventsCount": 0,
        "evaluated": 0,
        "scheduled": 0,
        "posted": 0,
        "opened": 0,
        "dismissed": 0,
        "actioned": 0,
        "negativeActions": 0,
        "suppressed": 0,
        "relevanceSumScaled": 0,
        "relevanceCount": 0,
        "fatigueSumScaled": 0,
        "fatigueCount": 0,
        "domains": {},
        "categories": {},
        "suppressions": {},
        "hours": {},
        "tiers": {},
    }


def _safe_rate(num: int, den: int) -> float:
    if den <= 0:
        return 0.0
    return round(min(1.0, max(0.0, float(num) / float(den))), 4)


def _merge_outcome_dict(dest: Dict[str, Dict[str, Any]], src: Dict[str, Any], extra_fields: tuple[str, ...] = ()) -> None:
    for k, raw in (src or {}).items():
        if not isinstance(raw, dict):
            continue
        entry = dest.setdefault(
            str(k),
            {
                "evaluated": 0,
                "scheduled": 0,
                "posted": 0,
                "opened": 0,
                "dismissed": 0,
                "actioned": 0,
                "negativeActions": 0,
                "suppressed": 0,
            },
        )
        for outcome in (
            "evaluated",
            "scheduled",
            "posted",
            "opened",
            "dismissed",
            "actioned",
            "negativeActions",
            "suppressed",
        ):
            entry[outcome] += int(raw.get(outcome, 0) or 0)
        for f in extra_fields:
            if f in raw and raw[f]:
                entry[f] = raw[f]


class NotificationsRepositoryProtocol(Protocol):
    def ingest_events(self, events: List[NotificationEventInput], now_ms: Optional[int] = None) -> Dict[str, Any]: ...

    def get_overview(
        self,
        range_key: NotificationsRange = "7d",
        now_ms: Optional[int] = None,
        *,
        force_refresh: bool = False,
        policy_cfg: Optional[Any] = None,
    ) -> Dict[str, Any]: ...


def _build_overview_from_daily_docs(
    range_key: NotificationsRange,
    day_keys: List[str],
    docs_by_day: Dict[str, Dict[str, Any]],
    now_dt: datetime,
    *,
    policy_cfg: Optional[Any] = None,
) -> Dict[str, Any]:
    totals = {
        "evaluated": 0,
        "scheduled": 0,
        "posted": 0,
        "opened": 0,
        "dismissed": 0,
        "actioned": 0,
        "negativeActions": 0,
        "suppressed": 0,
    }
    relevance_sum_scaled = 0
    relevance_count = 0
    fatigue_sum_scaled = 0
    fatigue_count = 0

    domain_totals: Dict[str, Dict[str, Any]] = {}
    category_totals: Dict[str, Dict[str, Any]] = {}
    suppression_totals: Dict[str, int] = {}
    hour_totals: Dict[str, Dict[str, Any]] = {}
    tier_totals: Dict[str, Dict[str, Any]] = {}
    trend: List[Dict[str, Any]] = []

    for dk in day_keys:
        doc = docs_by_day.get(dk) or {}
        day_posted = int(doc.get("posted", 0) or 0)
        day_opened = int(doc.get("opened", 0) or 0)
        day_dismissed = int(doc.get("dismissed", 0) or 0)
        day_actioned = int(doc.get("actioned", 0) or 0)
        day_negative = int(doc.get("negativeActions", 0) or 0)
        day_suppressed = int(doc.get("suppressed", 0) or 0)
        day_evaluated = int(doc.get("evaluated", 0) or 0)
        day_scheduled = int(doc.get("scheduled", 0) or 0)

        totals["evaluated"] += day_evaluated
        totals["scheduled"] += day_scheduled
        totals["posted"] += day_posted
        totals["opened"] += day_opened
        totals["dismissed"] += day_dismissed
        totals["actioned"] += day_actioned
        totals["negativeActions"] += day_negative
        totals["suppressed"] += day_suppressed

        relevance_sum_scaled += int(doc.get("relevanceSumScaled", 0) or 0)
        relevance_count += int(doc.get("relevanceCount", 0) or 0)
        fatigue_sum_scaled += int(doc.get("fatigueSumScaled", 0) or 0)
        fatigue_count += int(doc.get("fatigueCount", 0) or 0)

        _merge_outcome_dict(domain_totals, doc.get("domains") or {})
        _merge_outcome_dict(category_totals, doc.get("categories") or {}, extra_fields=("domain",))
        _merge_outcome_dict(hour_totals, doc.get("hours") or {})
        _merge_outcome_dict(tier_totals, doc.get("tiers") or {})

        for reason, cnt in (doc.get("suppressions") or {}).items():
            suppression_totals[str(reason)] = suppression_totals.get(str(reason), 0) + int(cnt or 0)

        trend.append(
            {
                "date": dk,
                "posted": day_posted,
                "opened": day_opened,
                "dismissed": day_dismissed,
                "actioned": day_actioned,
                "suppressed": day_suppressed,
            }
        )

    positive_actioned = max(0, totals["actioned"] - totals["negativeActions"])
    engaged = totals["opened"] + positive_actioned
    decision_denom = totals["posted"] + totals["suppressed"]

    by_domain: List[Dict[str, Any]] = []
    for dom in sorted(
        set(ALLOWED_NOTIFICATION_DOMAINS) | set(domain_totals.keys()),
        key=lambda d: (
            -(domain_totals.get(d, {}).get("posted", 0) + domain_totals.get(d, {}).get("suppressed", 0)),
            d,
        ),
    ):
        stats = domain_totals.get(dom) or {}
        d_posted = int(stats.get("posted", 0) or 0)
        d_opened = int(stats.get("opened", 0) or 0)
        d_actioned = int(stats.get("actioned", 0) or 0)
        d_negative = int(stats.get("negativeActions", 0) or 0)
        d_dismissed = int(stats.get("dismissed", 0) or 0)
        d_suppressed = int(stats.get("suppressed", 0) or 0)
        by_domain.append(
            {
                "domain": dom,
                "label": DOMAIN_LABELS.get(dom, dom.replace("_", " ").title()),
                "posted": d_posted,
                "opened": d_opened,
                "actioned": d_actioned,
                "negativeActions": d_negative,
                "dismissed": d_dismissed,
                "suppressed": d_suppressed,
                "openRate": _safe_rate(d_opened + max(0, d_actioned - d_negative), d_posted),
                "dismissalRate": _safe_rate(d_dismissed, d_posted),
            }
        )

    by_category: List[Dict[str, Any]] = []
    for cat_key, stats in sorted(
        category_totals.items(),
        key=lambda kv: (-(kv[1].get("posted", 0) + kv[1].get("suppressed", 0)), kv[0]),
    ):
        c_posted = int(stats.get("posted", 0) or 0)
        c_opened = int(stats.get("opened", 0) or 0)
        c_actioned = int(stats.get("actioned", 0) or 0)
        c_negative = int(stats.get("negativeActions", 0) or 0)
        c_dismissed = int(stats.get("dismissed", 0) or 0)
        c_suppressed = int(stats.get("suppressed", 0) or 0)
        by_category.append(
            {
                "category": cat_key,
                "domain": stats.get("domain", "system"),
                "posted": c_posted,
                "opened": c_opened,
                "actioned": c_actioned,
                "negativeActions": c_negative,
                "dismissed": c_dismissed,
                "suppressed": c_suppressed,
                "openRate": _safe_rate(c_opened + max(0, c_actioned - c_negative), c_posted),
                "dismissalRate": _safe_rate(c_dismissed, c_posted),
            }
        )

    suppression_breakdown = [
        {"reason": reason, "count": cnt}
        for reason, cnt in sorted(suppression_totals.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    suppression_groups = _build_suppression_groups(suppression_breakdown)

    hourly_performance: List[Dict[str, Any]] = []
    for hr in range(24):
        stats = hour_totals.get(f"{hr:02d}") or {}
        h_posted = int(stats.get("posted", 0) or 0)
        h_opened = int(stats.get("opened", 0) or 0)
        h_actioned = int(stats.get("actioned", 0) or 0)
        h_negative = int(stats.get("negativeActions", 0) or 0)
        h_dismissed = int(stats.get("dismissed", 0) or 0)
        h_suppressed = int(stats.get("suppressed", 0) or 0)
        hourly_performance.append(
            {
                "hour": hr,
                "posted": h_posted,
                "opened": h_opened,
                "actioned": h_actioned,
                "dismissed": h_dismissed,
                "suppressed": h_suppressed,
                "openRate": _safe_rate(h_opened + max(0, h_actioned - h_negative), h_posted),
            }
        )

    by_tier: List[Dict[str, Any]] = []
    for tier_num in (1, 2, 3):
        stats = tier_totals.get(f"tier_{tier_num}") or {}
        t_posted = int(stats.get("posted", 0) or 0)
        t_opened = int(stats.get("opened", 0) or 0)
        t_actioned = int(stats.get("actioned", 0) or 0)
        t_negative = int(stats.get("negativeActions", 0) or 0)
        t_dismissed = int(stats.get("dismissed", 0) or 0)
        t_suppressed = int(stats.get("suppressed", 0) or 0)
        by_tier.append(
            {
                "tier": tier_num,
                "posted": t_posted,
                "opened": t_opened,
                "actioned": t_actioned,
                "dismissed": t_dismissed,
                "suppressed": t_suppressed,
                "openRate": _safe_rate(t_opened + max(0, t_actioned - t_negative), t_posted),
            }
        )

    avg_relevance = round((relevance_sum_scaled / 1000.0) / relevance_count, 3) if relevance_count > 0 else None
    avg_fatigue = round((fatigue_sum_scaled / 1000.0) / fatigue_count, 3) if fatigue_count > 0 else None

    domain_suppressed_sum = sum(int(d.get("suppressed", 0) or 0) for d in by_domain)
    unengaged_count = max(0, totals["posted"] - totals["opened"] - totals["actioned"] - totals["dismissed"])

    daily_tier3_cap = int(getattr(policy_cfg, "defaultDailyTier3Cap", 2) or 2) if policy_cfg is not None else 2
    min_spacing_sec = int(getattr(policy_cfg, "minTier3SpacingSeconds", 14400) or 14400) if policy_cfg is not None else 14400
    same_title_cd = int(getattr(policy_cfg, "moviesNudgeCooldownSeconds", 64800) or 64800) if policy_cfg is not None else 64800
    min_rel_thr = float(getattr(policy_cfg, "minRelevanceThreshold", 0.42) or 0.42) if policy_cfg is not None else 0.42
    fatigue_mult = float(getattr(policy_cfg, "fatigueCooldownMultiplier", 1.25) or 1.25) if policy_cfg is not None else 1.25

    window_start_iso = f"{day_keys[0]}T00:00:00Z" if day_keys else now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    window_end_iso = f"{day_keys[-1]}T23:59:59Z" if day_keys else now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")

    return {
        "range": range_key,
        "windowSemantics": "utc_calendar_days",
        "windowStartIso": window_start_iso,
        "windowEndIso": window_end_iso,
        "generatedAt": now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "totals": {
            **totals,
            "unengaged": unengaged_count,
            "openRate": _safe_rate(engaged, totals["posted"]),
            "dismissalRate": _safe_rate(totals["dismissed"], totals["posted"]),
            "suppressionRate": _safe_rate(totals["suppressed"], decision_denom),
            "avgRelevanceScore": avg_relevance,
            "avgFatigueScore": avg_fatigue,
        },
        "funnel": {
            "evaluated": totals["evaluated"],
            "scheduled": totals["scheduled"],
            "posted": totals["posted"],
            "opened": totals["opened"],
            "actioned": totals["actioned"],
            "negativeActions": totals["negativeActions"],
            "dismissed": totals["dismissed"],
            "unengaged": unengaged_count,
            "suppressed": totals["suppressed"],
        },
        "reconciliation": {
            "countingUnit": "deduplicated_notification_events",
            "globalSuppressed": totals["suppressed"],
            "domainSuppressedSum": domain_suppressed_sum,
            "reconciled": totals["suppressed"] == domain_suppressed_sum,
        },
        "effectivePolicy": {
            "independentCategoryBudgets": True,
            "dailyMoviesTvCap": daily_tier3_cap,
            "dailyInboxCap": daily_tier3_cap,
            "globalAntiBurstSeconds": 7200,
            "moviesSpacingSeconds": min_spacing_sec,
            "inboxSpacingSeconds": max(min_spacing_sec, 21600) if policy_cfg is None else min_spacing_sec,
            "sameTitleCooldownSeconds": same_title_cd,
            "moviesNudgeCooldownSeconds": same_title_cd,
            "minRelevanceThreshold": min_rel_thr,
            "fatigueCooldownMultiplier": fatigue_mult,
        },
        "telemetryCapabilities": {
            "deliveryMechanism": "local_android_only",
            "pushProviderConfigured": False,
            "evaluatedEmitted": False,
            "scheduledEmitted": False,
            "tier1RemindersReportedOnPost": False,
            "collectionsImplemented": False,
            "postedSemantics": "client_reported_local_notify",
        },
        "byDomain": by_domain,
        "byCategory": by_category[:25],
        "byTier": by_tier,
        "suppressionBreakdown": suppression_breakdown,
        "suppressionGroups": suppression_groups,
        "hourlyPerformance": hourly_performance,
        "trend": trend,
    }


class InMemoryNotificationsRepository:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._dedup_events: Dict[str, int] = {}
        self._daily_docs: Dict[str, Dict[str, Any]] = {}

    def ingest_events(self, events: List[NotificationEventInput], now_ms: Optional[int] = None) -> Dict[str, Any]:
        current_ms = now_ms if now_ms is not None else _utc_now_ms()
        accepted = 0
        skipped = 0

        with self._lock:
            # Prune expired dedup entries boundedly
            if len(self._dedup_events) > 25_000:
                cutoff = current_ms - RETENTION_WINDOW_MS
                self._dedup_events = {k: v for k, v in self._dedup_events.items() if v >= cutoff}
                if len(self._dedup_events) > 25_000:
                    oldest_keys = sorted(self._dedup_events.items(), key=lambda kv: kv[1])[:5000]
                    for old_k, _ in oldest_keys:
                        self._dedup_events.pop(old_k, None)

            for ev in events:
                effective_ts = _normalize_event_ts(ev.timestampMs, current_ms)
                if effective_ts is None:
                    skipped += 1
                    continue
                if ev.eventId in self._dedup_events:
                    skipped += 1
                    continue
                self._dedup_events[ev.eventId] = effective_ts

                dk = _day_key(effective_ts)
                bucket = self._daily_docs.setdefault(dk, _new_day_bucket())
                is_negative_action = ev.outcome == "actioned" and (ev.actionType or "").strip().lower() == "not_interested"
                bucket["eventsCount"] += 1
                bucket[ev.outcome] = int(bucket.get(ev.outcome, 0) or 0) + 1
                if is_negative_action:
                    bucket["negativeActions"] = int(bucket.get("negativeActions", 0) or 0) + 1

                if ev.relevanceScore is not None:
                    bucket["relevanceSumScaled"] += int(round(ev.relevanceScore * 1000))
                    bucket["relevanceCount"] += 1
                if ev.fatigueScore is not None:
                    bucket["fatigueSumScaled"] += int(round(ev.fatigueScore * 1000))
                    bucket["fatigueCount"] += 1

                dom_entry = bucket["domains"].setdefault(ev.domain, {})
                dom_entry[ev.outcome] = int(dom_entry.get(ev.outcome, 0) or 0) + 1
                if is_negative_action:
                    dom_entry["negativeActions"] = int(dom_entry.get("negativeActions", 0) or 0) + 1

                cat_entry = bucket["categories"].setdefault(ev.category, {"domain": ev.domain})
                cat_entry["domain"] = ev.domain
                cat_entry[ev.outcome] = int(cat_entry.get(ev.outcome, 0) or 0) + 1
                if is_negative_action:
                    cat_entry["negativeActions"] = int(cat_entry.get("negativeActions", 0) or 0) + 1

                tier_entry = bucket["tiers"].setdefault(f"tier_{ev.tier}", {})
                tier_entry[ev.outcome] = int(tier_entry.get(ev.outcome, 0) or 0) + 1
                if is_negative_action:
                    tier_entry["negativeActions"] = int(tier_entry.get("negativeActions", 0) or 0) + 1

                if ev.outcome == "suppressed" and ev.suppressionReason:
                    bucket["suppressions"][ev.suppressionReason] = (
                        int(bucket["suppressions"].get(ev.suppressionReason, 0) or 0) + 1
                    )

                if ev.localHour is not None:
                    h_key = f"{ev.localHour:02d}"
                    h_entry = bucket["hours"].setdefault(h_key, {})
                    h_entry[ev.outcome] = int(h_entry.get(ev.outcome, 0) or 0) + 1
                    if is_negative_action:
                        h_entry["negativeActions"] = int(h_entry.get("negativeActions", 0) or 0) + 1

                accepted += 1

        return {"acceptedCount": accepted, "skippedDuplicates": skipped}

    def get_overview(
        self,
        range_key: NotificationsRange = "7d",
        now_ms: Optional[int] = None,
        *,
        force_refresh: bool = False,
        policy_cfg: Optional[Any] = None,
    ) -> Dict[str, Any]:
        _ = force_refresh
        current_ms = now_ms if now_ms is not None else _utc_now_ms()
        now_dt = datetime.fromtimestamp(current_ms / 1000.0, tz=timezone.utc)
        days_count = _range_days_count(range_key)
        day_keys = [
            (now_dt - timedelta(days=offset)).strftime("%Y-%m-%d")
            for offset in range(days_count - 1, -1, -1)
        ]
        with self._lock:
            docs_copy = {dk: copy.deepcopy(self._daily_docs.get(dk) or {}) for dk in day_keys}
        return _build_overview_from_daily_docs(range_key, day_keys, docs_copy, now_dt, policy_cfg=policy_cfg)


def _is_quota_or_rate_error(exc: Exception) -> bool:
    name = type(exc).__name__
    msg = str(exc).lower()
    return name in ("ResourceExhausted", "TooManyRequests") or "quota" in msg or "429" in msg


class FirestoreNotificationsRepository:
    def __init__(self, *, client: Optional[Any] = None, prefix: Optional[str] = None) -> None:
        self._client = client
        raw_prefix = (prefix if prefix is not None else os.environ.get("LATERBOX_FIRESTORE_COLLECTION_PREFIX", "")).strip()
        # Preserve legacy unprefixed prod collections when prefix is empty or "laterbox".
        self._col_prefix = f"{raw_prefix}_" if raw_prefix and raw_prefix != "laterbox" else ""
        self._cached_db_id: Optional[str] = None
        self._lock = threading.Lock()
        self._seen_cache: "OrderedDict[str, int]" = OrderedDict()
        self._overview_lock = threading.Lock()
        self._overview_cache: Dict[str, tuple[Dict[str, Any], float]] = {}
        self._stale_overview_cache: Dict[str, Dict[str, Any]] = {}
        self._cache_generation: int = 0
        self._fs_reads = 0
        self._fs_writes = 0
        self._fs_quota_errors = 0

    def _record_seen_locked(self, event_id: str, ts_ms: int) -> None:
        self._seen_cache[event_id] = ts_ms
        self._seen_cache.move_to_end(event_id)
        while len(self._seen_cache) > 10_000:
            self._seen_cache.popitem(last=False)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        from storage.sqlite_firestore import get_sqlite_firestore_client, is_sqlite_backend_enabled

        if is_sqlite_backend_enabled():
            with self._lock:
                if self._client is None:
                    self._client = get_sqlite_firestore_client()
                    self._cached_db_id = "sqlite"
                return self._client
        fb_firestore = _get_fb_firestore()
        if fb_firestore is None:
            raise RuntimeError("firebase_admin.firestore is unavailable")
        database_id = os.environ.get("LATERBOX_FIRESTORE_DATABASE_ID", "").strip()
        with self._lock:
            if self._client is not None and self._cached_db_id == database_id:
                return self._client
            app = get_firebase_app()
            client = (
                fb_firestore.client(app=app, database_id=database_id)
                if database_id
                else fb_firestore.client(app=app)
            )
            from config.repository import FirestoreConfigRepository

            self._client = FirestoreConfigRepository._configure_rest_transport(client)
            self._cached_db_id = database_id
            return self._client

    def _reset_client(self) -> None:
        with self._lock:
            self._client = None
            self._cached_db_id = None

    def ingest_events(self, events: List[NotificationEventInput], now_ms: Optional[int] = None) -> Dict[str, Any]:
        current_ms = now_ms if now_ms is not None else _utc_now_ms()
        fb_firestore = _get_fb_firestore()
        increment = (lambda n: fb_firestore.Increment(n)) if fb_firestore is not None else (lambda n: n)
        db = self._get_client()

        dedup_col = db.collection(f"{self._col_prefix}notification_events_dedup")
        daily_col = db.collection(f"{self._col_prefix}notification_daily")
        expire_dt = datetime.fromtimestamp((current_ms + RETENTION_WINDOW_MS) / 1000.0, tz=timezone.utc)

        accepted = 0
        skipped = 0
        per_day: Dict[str, Dict[str, Any]] = {}

        # Pre-filter invalid timestamps and in-memory/intra-batch duplicates before touching Firestore.
        candidates: List[Tuple[NotificationEventInput, int, Any]] = []
        batch_seen_ids: set[str] = set()
        for ev in events:
            effective_ts = _normalize_event_ts(ev.timestampMs, current_ms)
            if effective_ts is None:
                skipped += 1
                continue
            if ev.eventId in batch_seen_ids:
                skipped += 1
                continue
            with self._lock:
                if ev.eventId in self._seen_cache:
                    skipped += 1
                    continue
            batch_seen_ids.add(ev.eventId)
            candidates.append((ev, effective_ts, dedup_col.document(ev.eventId)))

        # Resolve which candidates are new without eagerly committing dedup markers before rollups.
        use_atomic_batch = bool(candidates and hasattr(db, "get_all") and hasattr(db, "batch"))
        new_candidates: List[Tuple[NotificationEventInput, int, Any]] = []
        eager_created_refs: List[Any] = []
        remaining_candidates = list(candidates)

        for attempt in range(3 if use_atomic_batch else 1):
            new_candidates = []
            per_day = {}
            if use_atomic_batch:
                refs = [ref for _, _, ref in remaining_candidates]
                self._fs_reads += len(refs)
                record_firestore_op(
                    repository="notifications_intel",
                    collection="notification_events_dedup",
                    op_type="batch_read",
                    count=len(refs),
                )
                existing_ids: set[str] = set()
                for snap in db.get_all(refs):
                    if getattr(snap, "exists", False):
                        existing_ids.add(str(getattr(snap, "id", "")))
                for ev, effective_ts, dedup_ref in remaining_candidates:
                    if ev.eventId in existing_ids:
                        with self._lock:
                            self._record_seen_locked(ev.eventId, current_ms)
                        skipped += 1
                        continue
                    new_candidates.append((ev, effective_ts, dedup_ref))
            else:
                for ev, effective_ts, dedup_ref in remaining_candidates:
                    try:
                        dedup_ref.create({"createdAtMs": current_ms, "expireAt": expire_dt})
                    except Exception as exc:
                        if "AlreadyExists" in type(exc).__name__ or "already exists" in str(exc).lower():
                            with self._lock:
                                self._record_seen_locked(ev.eventId, current_ms)
                            skipped += 1
                            continue
                        raise
                    eager_created_refs.append(dedup_ref)
                    new_candidates.append((ev, effective_ts, dedup_ref))

            for ev, effective_ts, _ in new_candidates:
                dk = _day_key(effective_ts)
                day_acc = per_day.setdefault(dk, _new_day_bucket())
                is_negative_action = ev.outcome == "actioned" and (ev.actionType or "").strip().lower() == "not_interested"
                day_acc["eventsCount"] += 1
                day_acc[ev.outcome] += 1
                if is_negative_action:
                    day_acc["negativeActions"] += 1

                if ev.relevanceScore is not None:
                    day_acc["relevanceSumScaled"] += int(round(ev.relevanceScore * 1000))
                    day_acc["relevanceCount"] += 1
                if ev.fatigueScore is not None:
                    day_acc["fatigueSumScaled"] += int(round(ev.fatigueScore * 1000))
                    day_acc["fatigueCount"] += 1

                dom_entry = day_acc["domains"].setdefault(ev.domain, {})
                dom_entry[ev.outcome] = int(dom_entry.get(ev.outcome, 0) or 0) + 1
                if is_negative_action:
                    dom_entry["negativeActions"] = int(dom_entry.get("negativeActions", 0) or 0) + 1

                cat_entry = day_acc["categories"].setdefault(ev.category, {"domain": ev.domain})
                cat_entry["domain"] = ev.domain
                cat_entry[ev.outcome] = int(cat_entry.get(ev.outcome, 0) or 0) + 1
                if is_negative_action:
                    cat_entry["negativeActions"] = int(cat_entry.get("negativeActions", 0) or 0) + 1

                tier_entry = day_acc["tiers"].setdefault(f"tier_{ev.tier}", {})
                tier_entry[ev.outcome] = int(tier_entry.get(ev.outcome, 0) or 0) + 1
                if is_negative_action:
                    tier_entry["negativeActions"] = int(tier_entry.get("negativeActions", 0) or 0) + 1

                if ev.outcome == "suppressed" and ev.suppressionReason:
                    day_acc["suppressions"][ev.suppressionReason] = (
                        int(day_acc["suppressions"].get(ev.suppressionReason, 0) or 0) + 1
                    )

                if ev.localHour is not None:
                    h_key = f"{ev.localHour:02d}"
                    h_entry = day_acc["hours"].setdefault(h_key, {})
                    h_entry[ev.outcome] = int(h_entry.get(ev.outcome, 0) or 0) + 1
                    if is_negative_action:
                        h_entry["negativeActions"] = int(h_entry.get("negativeActions", 0) or 0) + 1

            if per_day:
                batch = db.batch()
                if use_atomic_batch:
                    for _, _, dedup_ref in new_candidates:
                        if hasattr(batch, "create"):
                            batch.create(dedup_ref, {"createdAtMs": current_ms, "expireAt": expire_dt})
                        else:
                            batch.set(dedup_ref, {"createdAtMs": current_ms, "expireAt": expire_dt})
                for dk, acc in per_day.items():
                    doc_payload: Dict[str, Any] = {
                        "date": dk,
                        "expireAt": expire_dt,
                        "eventsCount": increment(acc["eventsCount"]),
                        "evaluated": increment(acc["evaluated"]),
                        "scheduled": increment(acc["scheduled"]),
                        "posted": increment(acc["posted"]),
                        "opened": increment(acc["opened"]),
                        "dismissed": increment(acc["dismissed"]),
                        "actioned": increment(acc["actioned"]),
                        "negativeActions": increment(acc["negativeActions"]),
                        "suppressed": increment(acc["suppressed"]),
                        "relevanceSumScaled": increment(acc["relevanceSumScaled"]),
                        "relevanceCount": increment(acc["relevanceCount"]),
                        "fatigueSumScaled": increment(acc["fatigueSumScaled"]),
                        "fatigueCount": increment(acc["fatigueCount"]),
                    }
                    if acc["domains"]:
                        doc_payload["domains"] = {
                            dom: {k: increment(v) for k, v in stats.items()}
                            for dom, stats in acc["domains"].items()
                        }
                    if acc["categories"]:
                        doc_payload["categories"] = {
                            cat: {
                                k: (v if k == "domain" else increment(v))
                                for k, v in stats.items()
                            }
                            for cat, stats in acc["categories"].items()
                        }
                    if acc["tiers"]:
                        doc_payload["tiers"] = {
                            t_key: {k: increment(v) for k, v in stats.items()}
                            for t_key, stats in acc["tiers"].items()
                        }
                    if acc["suppressions"]:
                        doc_payload["suppressions"] = {
                            reason: increment(cnt) for reason, cnt in acc["suppressions"].items()
                        }
                    if acc["hours"]:
                        doc_payload["hours"] = {
                            hr: {k: increment(v) for k, v in stats.items()}
                            for hr, stats in acc["hours"].items()
                        }
                    batch.set(daily_col.document(dk), doc_payload, merge=True)
                try:
                    batch.commit()
                    written_docs = (len(new_candidates) if use_atomic_batch else 0) + len(per_day)
                    self._fs_writes += written_docs
                    record_firestore_op(
                        repository="notifications_intel",
                        collection="notification_batch",
                        op_type="write",
                        count=written_docs,
                    )
                    break
                except Exception as exc:
                    is_exists = "AlreadyExists" in type(exc).__name__ or "already exists" in str(exc).lower()
                    if use_atomic_batch and is_exists and attempt < 2:
                        remaining_candidates = new_candidates
                        time.sleep(0.02 * (attempt + 1))
                        continue
                    # Best-effort rollback for fallback path where markers were created eagerly.
                    for ref in eager_created_refs:
                        try:
                            if hasattr(ref, "delete"):
                                ref.delete()
                        except Exception:
                            pass
                    raise
            else:
                break

        with self._lock:
            for ev, _, _ in new_candidates:
                self._record_seen_locked(ev.eventId, current_ms)
        accepted = len(new_candidates)
        if accepted > 0:
            with self._overview_lock:
                self._cache_generation += 1
                self._overview_cache.clear()

        return {"acceptedCount": accepted, "skippedDuplicates": skipped}

    def get_overview(
        self,
        range_key: NotificationsRange = "7d",
        now_ms: Optional[int] = None,
        *,
        force_refresh: bool = False,
        policy_cfg: Optional[Any] = None,
    ) -> Dict[str, Any]:
        if now_ms is None and not force_refresh:
            with self._overview_lock:
                cached = self._overview_cache.get(str(range_key))
                if cached and cached[1] > time.monotonic():
                    return copy.deepcopy(cached[0])

        with self._overview_lock:
            load_generation = self._cache_generation

        current_ms = now_ms if now_ms is not None else _utc_now_ms()
        now_dt = datetime.fromtimestamp(current_ms / 1000.0, tz=timezone.utc)
        days_count = _range_days_count(range_key)
        day_keys = [
            (now_dt - timedelta(days=offset)).strftime("%Y-%m-%d")
            for offset in range(days_count - 1, -1, -1)
        ]

        try:
            db = self._get_client()
            daily_col = db.collection(f"{self._col_prefix}notification_daily")
            refs = [daily_col.document(dk) for dk in day_keys]
            docs_by_day: Dict[str, Dict[str, Any]] = {}
            if refs:
                self._fs_reads += len(refs)
                record_firestore_op(
                    repository="notifications_intel",
                    collection="notification_daily",
                    op_type="batch_read",
                    count=len(refs),
                )
            for snap in db.get_all(refs):
                if snap.exists:
                    data = snap.to_dict() or {}
                    docs_by_day[snap.id] = data

            result = _build_overview_from_daily_docs(range_key, day_keys, docs_by_day, now_dt, policy_cfg=policy_cfg)
            if now_ms is None:
                ttl_sec = max(
                    10.0,
                    float(os.environ.get("LATERBOX_NOTIF_OVERVIEW_CACHE_TTL_SEC", "600.0") or 600.0),
                )
                with self._overview_lock:
                    if self._cache_generation == load_generation:
                        self._overview_cache[str(range_key)] = (copy.deepcopy(result), time.monotonic() + ttl_sec)
                        self._stale_overview_cache[str(range_key)] = copy.deepcopy(result)
            return result
        except Exception as exc:
            if _is_quota_or_rate_error(exc):
                self._fs_quota_errors += 1
                self._reset_client()
                if now_ms is None:
                    with self._overview_lock:
                        stale = self._stale_overview_cache.get(str(range_key))
                        if stale is not None:
                            stale_copy = copy.deepcopy(stale)
                            stale_copy["stale"] = True
                            stale_copy["quotaDegraded"] = True
                            self._overview_cache[str(range_key)] = (stale_copy, time.monotonic() + 60.0)
                            return copy.deepcopy(stale_copy)
            raise


_repo_lock = threading.Lock()
_notifications_repo: Optional[NotificationsRepositoryProtocol] = None


def set_notifications_repository_for_testing(repo: Optional[NotificationsRepositoryProtocol]) -> None:
    global _notifications_repo
    with _repo_lock:
        _notifications_repo = repo


def get_notifications_repository() -> NotificationsRepositoryProtocol:
    global _notifications_repo
    from storage.sqlite_firestore import is_sqlite_backend_enabled

    with _repo_lock:
        if _notifications_repo is not None:
            return _notifications_repo
        if is_sqlite_backend_enabled():
            _notifications_repo = FirestoreNotificationsRepository()
            return _notifications_repo
        has_creds = bool(
            os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
            or os.environ.get("FIREBASE_CREDENTIALS_JSON", "").strip()
            or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
            or (
                os.environ.get("FIREBASE_PROJECT_ID", "").strip()
                and os.environ.get("FIREBASE_CLIENT_EMAIL", "").strip()
                and os.environ.get("FIREBASE_PRIVATE_KEY", "").strip()
            )
        )
        if has_creds and _get_fb_firestore() is not None:
            _notifications_repo = FirestoreNotificationsRepository()
        else:
            _notifications_repo = InMemoryNotificationsRepository()
        return _notifications_repo
