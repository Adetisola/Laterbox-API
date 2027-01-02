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
    NON_POSITIVE_ACTION_TYPES,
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
# Outside _SAFE_META_TOKEN_RE (^[A-Za-z0-9_.:-]{1,64}$) so missing versions
# can never collide with an explicit policyVersion="unspecified" input.
MISSING_POLICY_VERSION_KEY = "$missing"

DOMAIN_LABELS = {
    "movies_tv": "Watch Tab",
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


ALL_OUTCOME_KEYS = (
    "evaluated",
    "eligible",
    "scheduled",
    "deferred",
    "candidate_expired",
    "posted",
    "opened",
    "dismissed",
    "actioned",
    "negativeActions",
    "nonPositiveActions",
    "suppressed",
    "resulting_playback",
    "resulting_qualified_watch",
    "return_watch",
)

MAX_DAILY_INLINE_INSTANCES = 500
_ATTENTION_NOTE = "OS notification post (postedToOs) does not prove human attention."


def _ensure_notif_instances_table(db: Any) -> bool:
    conn = getattr(db, "_conn", None)
    lock = getattr(db, "_lock", None)
    if conn is None or lock is None:
        return False
    # Aligns 1:1 with storage/sqlite_firestore.py schema
    with lock:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS lb_notif_instances (
                instance_id TEXT PRIMARY KEY,
                local_day TEXT NOT NULL,
                category TEXT NOT NULL,
                domain TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                experiment_id TEXT NOT NULL,
                experiment_arm TEXT NOT NULL,
                evaluated INTEGER NOT NULL DEFAULT 0,
                eligible INTEGER NOT NULL DEFAULT 0,
                suppressed INTEGER NOT NULL DEFAULT 0,
                deferred INTEGER NOT NULL DEFAULT 0,
                scheduled INTEGER NOT NULL DEFAULT 0,
                posted INTEGER NOT NULL DEFAULT 0,
                opened INTEGER NOT NULL DEFAULT 0,
                actioned INTEGER NOT NULL DEFAULT 0,
                dismissed INTEGER NOT NULL DEFAULT 0,
                playback_started INTEGER NOT NULL DEFAULT 0,
                qualified_watch INTEGER NOT NULL DEFAULT 0,
                return_watch INTEGER NOT NULL DEFAULT 0,
                suppression_reason TEXT,
                positive_action INTEGER NOT NULL DEFAULT 0,
                negative_action INTEGER NOT NULL DEFAULT 0,
                updated_at_ms INTEGER NOT NULL
            );
            """
        )
        notif_cols = {
            str(row[1])
            for row in conn.execute("PRAGMA table_info(lb_notif_instances);").fetchall()
        }
        for col_name in ("positive_action", "negative_action"):
            if col_name not in notif_cols:
                try:
                    conn.execute(
                        f"ALTER TABLE lb_notif_instances ADD COLUMN {col_name} INTEGER NOT NULL DEFAULT 0;"
                    )
                except Exception as exc:
                    if "duplicate column name" not in str(exc).lower():
                        raise
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_lb_notif_instances_day_category ON lb_notif_instances(local_day, category);"
        )
    return True


def _apply_instance_event(inst: Dict[str, Any], ev: NotificationEventInput, day_str: str, is_negative: bool, is_positive_action: bool) -> Dict[str, Any]:
    inst["instanceId"] = ev.notificationInstanceId
    inst.setdefault("localDay", day_str)
    inst["domain"] = ev.domain
    inst["category"] = ev.category
    inst["tier"] = int(ev.tier)
    if ev.policyVersion:
        inst["policyVersion"] = ev.policyVersion
    if ev.experimentId:
        inst["experimentId"] = ev.experimentId
    if ev.experimentArm:
        inst["experimentArm"] = ev.experimentArm
    outcome = ev.outcome
    inst[outcome] = 1
    if is_negative:
        inst["negative_actioned"] = 1
    if is_positive_action:
        inst["positive_actioned"] = 1
    return inst


def _new_day_bucket() -> Dict[str, Any]:
    bucket: Dict[str, Any] = {
        "eventsCount": 0,
        "relevanceSumScaled": 0,
        "relevanceCount": 0,
        "fatigueSumScaled": 0,
        "fatigueCount": 0,
        "domains": {},
        "categories": {},
        "suppressions": {},
        "hours": {},
        "tiers": {},
        "policyVersions": {},
        "instances": {},
    }
    for key in ALL_OUTCOME_KEYS:
        bucket[key] = 0
    return bucket


def _build_effective_policy_dict(policy_cfg: Optional[Any]) -> Dict[str, Any]:
    daily_tier3_cap = int(getattr(policy_cfg, "dailyTier3Cap", 4) if policy_cfg is not None else 4)
    daily_movies_cap = int(getattr(policy_cfg, "dailyMoviesTvCap", 3) if policy_cfg is not None else 3)
    daily_inbox_cap = int(getattr(policy_cfg, "dailyInboxCap", 2) if policy_cfg is not None else 2)
    min_movies_spacing = int(getattr(policy_cfg, "minMoviesTvSpacingSeconds", 14400) if policy_cfg is not None else 14400)
    min_inbox_spacing = int(getattr(policy_cfg, "minInboxSpacingSeconds", 21600) if policy_cfg is not None else 21600)
    global_anti_burst = int(getattr(policy_cfg, "globalAntiBurstSpacingSeconds", 7200) if policy_cfg is not None else 7200)
    same_title_cd = int(getattr(policy_cfg, "moviesNudgeCooldownSeconds", 64800) if policy_cfg is not None else 64800)
    min_rel_thr = float(getattr(policy_cfg, "minRelevanceThreshold", 0.45) if policy_cfg is not None else 0.45)
    fatigue_mult = float(getattr(policy_cfg, "fatigueCooldownMultiplier", 1.5) if policy_cfg is not None else 1.5)
    return {
        "independentCategoryBudgets": True,
        "dailyTier3Cap": daily_tier3_cap,
        "dailyMoviesTvCap": daily_movies_cap,
        "dailyInboxCap": daily_inbox_cap,
        "minMoviesTvSpacingSeconds": min_movies_spacing,
        "minInboxSpacingSeconds": min_inbox_spacing,
        "globalAntiBurstSpacingSeconds": global_anti_burst,
        "globalAntiBurstSeconds": global_anti_burst,
        "moviesSpacingSeconds": min_movies_spacing,
        "inboxSpacingSeconds": min_inbox_spacing,
        "sameTitleCooldownSeconds": same_title_cd,
        "moviesNudgeCooldownSeconds": same_title_cd,
        "minRelevanceThreshold": min_rel_thr,
        "fatigueCooldownMultiplier": fatigue_mult,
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
            {outcome: 0 for outcome in ALL_OUTCOME_KEYS},
        )
        for outcome in ALL_OUTCOME_KEYS:
            entry[outcome] = int(entry.get(outcome, 0) or 0) + int(raw.get(outcome, 0) or 0)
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
    instances: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    totals = {outcome: 0 for outcome in ALL_OUTCOME_KEYS}
    relevance_sum_scaled = 0
    relevance_count = 0
    fatigue_sum_scaled = 0
    fatigue_count = 0

    domain_totals: Dict[str, Dict[str, Any]] = {}
    category_totals: Dict[str, Dict[str, Any]] = {}
    policy_version_totals: Dict[str, Dict[str, Any]] = {}
    suppression_totals: Dict[str, int] = {}
    hour_totals: Dict[str, Dict[str, Any]] = {}
    tier_totals: Dict[str, Dict[str, Any]] = {}
    trend: List[Dict[str, Any]] = []
    inline_instances_by_id: Dict[str, Dict[str, Any]] = {}

    for dk in day_keys:
        doc = docs_by_day.get(dk) or {}
        for outcome in ALL_OUTCOME_KEYS:
            totals[outcome] += int(doc.get(outcome, 0) or 0)

        relevance_sum_scaled += int(doc.get("relevanceSumScaled", 0) or 0)
        relevance_count += int(doc.get("relevanceCount", 0) or 0)
        fatigue_sum_scaled += int(doc.get("fatigueSumScaled", 0) or 0)
        fatigue_count += int(doc.get("fatigueCount", 0) or 0)

        _merge_outcome_dict(domain_totals, doc.get("domains") or {})
        _merge_outcome_dict(category_totals, doc.get("categories") or {}, extra_fields=("domain",))
        _merge_outcome_dict(policy_version_totals, doc.get("policyVersions") or {})
        _merge_outcome_dict(hour_totals, doc.get("hours") or {})
        _merge_outcome_dict(tier_totals, doc.get("tiers") or {})

        for reason, cnt in (doc.get("suppressions") or {}).items():
            suppression_totals[str(reason)] = suppression_totals.get(str(reason), 0) + int(cnt or 0)

        for inst_id, raw_inst in (doc.get("instances") or {}).items():
            if not isinstance(raw_inst, dict):
                continue
            merged_inst = inline_instances_by_id.setdefault(str(inst_id), {})
            for k, v in raw_inst.items():
                if isinstance(v, (int, bool)):
                    merged_inst[k] = 1 if (merged_inst.get(k) or v) else 0
                elif v:
                    merged_inst[k] = v

        day_posted = int(doc.get("posted", 0) or 0)
        trend.append(
            {
                "date": dk,
                "posted": day_posted,
                "postedToOs": day_posted,
                "delivered": day_posted,
                "opened": int(doc.get("opened", 0) or 0),
                "dismissed": int(doc.get("dismissed", 0) or 0),
                "actioned": int(doc.get("actioned", 0) or 0),
                "suppressed": int(doc.get("suppressed", 0) or 0),
                "deferred": int(doc.get("deferred", 0) or 0),
            }
        )

    # Combine explicit SQLite/InMemory instance records with inline Firestore instances (dedup by id)
    joined_instances: Dict[str, Dict[str, Any]] = dict(inline_instances_by_id)
    if instances:
        for row in instances:
            iid = str(row.get("instanceId") or row.get("instance_id") or "")
            if not iid:
                continue
            prev = joined_instances.get(iid, {})
            merged = dict(prev)
            for k, v in row.items():
                if k in ("positive_actioned", "negative_actioned") and prev.get(k) and not v:
                    continue
                if v not in (None, ""):
                    merged[k] = v
            joined_instances[iid] = merged

    instance_posted = 0
    instance_opened = 0
    instance_actioned = 0
    instance_dismissed = 0
    instance_non_positive = 0
    instance_engaged_or_dismissed = 0
    instance_positive_engaged = 0
    domain_inst_stats: Dict[str, Dict[str, int]] = {}
    category_inst_stats: Dict[str, Dict[str, int]] = {}
    tier_inst_stats: Dict[str, Dict[str, int]] = {}

    def _bump_inst_slice(bucket_map: Dict[str, Dict[str, int]], key: str, *, p: bool, o: bool, a: bool, pos_a: bool, non_pos: bool) -> None:
        if not key:
            return
        st = bucket_map.setdefault(
            key,
            {"posted": 0, "opened": 0, "actioned": 0, "non_positive": 0, "positive_engaged": 0},
        )
        if p:
            st["posted"] += 1
            if o or pos_a:
                st["positive_engaged"] += 1
        if o:
            st["opened"] += 1
        if a:
            st["actioned"] += 1
        if non_pos:
            st["non_positive"] += 1

    for inst in joined_instances.values():
        p = bool(inst.get("posted"))
        o = bool(inst.get("opened"))
        a = bool(inst.get("actioned"))
        d = bool(inst.get("dismissed"))
        pos_a = bool(inst.get("positive_actioned"))
        neg_a = bool(inst.get("negative_actioned"))
        non_pos_a = bool(inst.get("non_positive_actioned")) or neg_a or (a and not pos_a)
        if p:
            instance_posted += 1
            if o or a or d:
                instance_engaged_or_dismissed += 1
            if o or pos_a:
                instance_positive_engaged += 1
        if o:
            instance_opened += 1
        if a:
            instance_actioned += 1
        if d:
            instance_dismissed += 1
        if non_pos_a:
            instance_non_positive += 1

        inst_dom = str(inst.get("domain") or "").strip()
        inst_cat = str(inst.get("category") or "").strip()
        inst_tier = inst.get("tier")
        _bump_inst_slice(domain_inst_stats, inst_dom, p=p, o=o, a=a, pos_a=pos_a, non_pos=non_pos_a)
        _bump_inst_slice(category_inst_stats, inst_cat, p=p, o=o, a=a, pos_a=pos_a, non_pos=non_pos_a)
        if inst_tier in (1, 2, 3):
            _bump_inst_slice(tier_inst_stats, f"tier_{inst_tier}", p=p, o=o, a=a, pos_a=pos_a, non_pos=non_pos_a)

    # Fallback non-instance counts for legacy events without notificationInstanceId
    legacy_posted = max(0, totals["posted"] - instance_posted)
    legacy_opened = max(0, totals["opened"] - instance_opened)
    legacy_actioned = max(0, totals["actioned"] - instance_actioned)
    legacy_dismissed = max(0, totals["dismissed"] - instance_dismissed)
    legacy_non_positive = min(legacy_actioned, max(0, totals["nonPositiveActions"] - instance_non_positive))
    legacy_positive_actioned = max(0, legacy_actioned - legacy_non_positive)
    legacy_unengaged = max(0, legacy_posted - legacy_opened - legacy_actioned - legacy_dismissed)

    unengaged_count = max(0, instance_posted - instance_engaged_or_dismissed) + legacy_unengaged
    engaged = instance_positive_engaged + legacy_opened + legacy_positive_actioned
    decision_denom = totals["posted"] + totals["suppressed"]

    def _row_non_positive(stats: Dict[str, Any]) -> int:
        return max(
            int(stats.get("nonPositiveActions", 0) or 0),
            int(stats.get("negativeActions", 0) or 0),
        )

    def _slice_engaged(
        raw_opened: int,
        raw_actioned: int,
        raw_non_pos: int,
        inst_slice: Optional[Dict[str, int]],
    ) -> int:
        if not inst_slice or inst_slice.get("posted", 0) <= 0:
            return raw_opened + max(0, raw_actioned - raw_non_pos)
        rem_opened = max(0, raw_opened - inst_slice["opened"])
        rem_actioned = max(0, raw_actioned - inst_slice["actioned"])
        rem_non_pos = min(rem_actioned, max(0, raw_non_pos - inst_slice["non_positive"]))
        rem_pos_actioned = max(0, rem_actioned - rem_non_pos)
        return inst_slice["positive_engaged"] + rem_opened + rem_pos_actioned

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
        d_non_pos = _row_non_positive(stats)
        d_dismissed = int(stats.get("dismissed", 0) or 0)
        d_suppressed = int(stats.get("suppressed", 0) or 0)
        d_engaged = _slice_engaged(d_opened, d_actioned, d_non_pos, domain_inst_stats.get(dom))
        by_domain.append(
            {
                "domain": dom,
                "label": DOMAIN_LABELS.get(dom, dom.replace("_", " ").title()),
                "posted": d_posted,
                "postedToOs": d_posted,
                "delivered": d_posted,
                "opened": d_opened,
                "actioned": d_actioned,
                "negativeActions": d_negative,
                "dismissed": d_dismissed,
                "suppressed": d_suppressed,
                "deferred": int(stats.get("deferred", 0) or 0),
                "openRate": _safe_rate(d_engaged, d_posted),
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
        c_non_pos = _row_non_positive(stats)
        c_dismissed = int(stats.get("dismissed", 0) or 0)
        c_suppressed = int(stats.get("suppressed", 0) or 0)
        c_engaged = _slice_engaged(c_opened, c_actioned, c_non_pos, category_inst_stats.get(cat_key))
        by_category.append(
            {
                "category": cat_key,
                "domain": stats.get("domain", "system"),
                "evaluated": int(stats.get("evaluated", 0) or 0),
                "eligible": int(stats.get("eligible", 0) or 0),
                "scheduled": int(stats.get("scheduled", 0) or 0),
                "deferred": int(stats.get("deferred", 0) or 0),
                "candidateExpired": int(stats.get("candidate_expired", 0) or 0),
                "posted": c_posted,
                "postedToOs": c_posted,
                "delivered": c_posted,
                "opened": c_opened,
                "actioned": c_actioned,
                "negativeActions": c_negative,
                "dismissed": c_dismissed,
                "suppressed": c_suppressed,
                "attributedPlaybackStarts": int(stats.get("resulting_playback", 0) or 0),
                "attributedQualifiedWatches": int(stats.get("resulting_qualified_watch", 0) or 0),
                "returnWatchingAfterNotif": int(stats.get("return_watch", 0) or 0),
                "openRate": _safe_rate(c_engaged, c_posted),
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
        h_non_pos = _row_non_positive(stats)
        h_dismissed = int(stats.get("dismissed", 0) or 0)
        h_suppressed = int(stats.get("suppressed", 0) or 0)
        hourly_performance.append(
            {
                "hour": hr,
                "posted": h_posted,
                "postedToOs": h_posted,
                "opened": h_opened,
                "actioned": h_actioned,
                "dismissed": h_dismissed,
                "suppressed": h_suppressed,
                "openRate": _safe_rate(h_opened + max(0, h_actioned - h_non_pos), h_posted),
            }
        )

    by_tier: List[Dict[str, Any]] = []
    for tier_num in (1, 2, 3):
        tier_key = f"tier_{tier_num}"
        stats = tier_totals.get(tier_key) or {}
        t_posted = int(stats.get("posted", 0) or 0)
        t_opened = int(stats.get("opened", 0) or 0)
        t_actioned = int(stats.get("actioned", 0) or 0)
        t_non_pos = _row_non_positive(stats)
        t_dismissed = int(stats.get("dismissed", 0) or 0)
        t_suppressed = int(stats.get("suppressed", 0) or 0)
        t_engaged = _slice_engaged(t_opened, t_actioned, t_non_pos, tier_inst_stats.get(tier_key))
        by_tier.append(
            {
                "tier": tier_num,
                "posted": t_posted,
                "postedToOs": t_posted,
                "opened": t_opened,
                "actioned": t_actioned,
                "dismissed": t_dismissed,
                "suppressed": t_suppressed,
                "openRate": _safe_rate(t_engaged, t_posted),
            }
        )

    # Reconcile legacy/unversioned events omitted from historical `policyVersions` maps
    pv_tracked_sums = {
        outcome: sum(int(stats.get(outcome, 0) or 0) for stats in policy_version_totals.values())
        for outcome in (
            "evaluated",
            "eligible",
            "posted",
            "opened",
            "actioned",
            "dismissed",
            "suppressed",
            "deferred",
            "resulting_playback",
            "resulting_qualified_watch",
            "return_watch",
        )
    }
    unversioned_rem = {
        outcome: max(0, int(totals.get(outcome, 0) or 0) - pv_tracked_sums[outcome])
        for outcome in pv_tracked_sums
    }
    if any(v > 0 for v in unversioned_rem.values()):
        missing_bucket = policy_version_totals.setdefault(MISSING_POLICY_VERSION_KEY, {o: 0 for o in ALL_OUTCOME_KEYS})
        for outcome, rem in unversioned_rem.items():
            if rem > 0:
                missing_bucket[outcome] = int(missing_bucket.get(outcome, 0) or 0) + rem

    by_policy_version: List[Dict[str, Any]] = [
        {
            "policyVersion": "unspecified" if pv == MISSING_POLICY_VERSION_KEY else pv,
            "policyVersionSpecified": pv != MISSING_POLICY_VERSION_KEY,
            "evaluated": int(stats.get("evaluated", 0) or 0),
            "eligible": int(stats.get("eligible", 0) or 0),
            "postedToOs": int(stats.get("posted", 0) or 0),
            "opened": int(stats.get("opened", 0) or 0),
            "actioned": int(stats.get("actioned", 0) or 0),
            "dismissed": int(stats.get("dismissed", 0) or 0),
            "suppressed": int(stats.get("suppressed", 0) or 0),
            "deferred": int(stats.get("deferred", 0) or 0),
            "attributedPlaybackStarts": int(stats.get("resulting_playback", 0) or 0),
            "attributedQualifiedWatches": int(stats.get("resulting_qualified_watch", 0) or 0),
            "returnWatchingAfterNotif": int(stats.get("return_watch", 0) or 0),
        }
        for pv, stats in sorted(
            policy_version_totals.items(),
            key=lambda kv: (kv[0] == MISSING_POLICY_VERSION_KEY, kv[0] == "unspecified", kv[0]),
        )
    ]

    avg_relevance = round((relevance_sum_scaled / 1000.0) / relevance_count, 3) if relevance_count > 0 else None
    avg_fatigue = round((fatigue_sum_scaled / 1000.0) / fatigue_count, 3) if fatigue_count > 0 else None
    domain_suppressed_sum = sum(int(d.get("suppressed", 0) or 0) for d in by_domain)

    effective_policy = _build_effective_policy_dict(policy_cfg)

    window_start_iso = f"{day_keys[0]}T00:00:00Z" if day_keys else now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    window_end_iso = f"{day_keys[-1]}T23:59:59Z" if day_keys else now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")

    return {
        "range": range_key,
        "windowSemantics": "utc_calendar_days",
        "windowStartIso": window_start_iso,
        "windowEndIso": window_end_iso,
        "generatedAt": now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "attentionNote": _ATTENTION_NOTE,
        "totals": {
            **totals,
            "postedToOs": totals["posted"],
            "delivered": totals["posted"],
            "unengaged": unengaged_count,
            "openRate": _safe_rate(engaged, totals["posted"]),
            "dismissalRate": _safe_rate(totals["dismissed"], totals["posted"]),
            "suppressionRate": _safe_rate(totals["suppressed"], decision_denom),
            "avgRelevanceScore": avg_relevance,
            "avgFatigueScore": avg_fatigue,
            "attributedPlaybackStarts": totals["resulting_playback"],
            "attributedQualifiedWatches": totals["resulting_qualified_watch"],
            "returnWatchingAfterNotif": totals["return_watch"],
        },
        "funnel": {
            "evaluated": totals["evaluated"],
            "eligible": totals["eligible"],
            "scheduled": totals["scheduled"],
            "deferred": totals["deferred"],
            "candidate_expired": totals["candidate_expired"],
            "posted": totals["posted"],
            "postedToOs": totals["posted"],
            "delivered": totals["posted"],
            "opened": totals["opened"],
            "actioned": totals["actioned"],
            "negativeActions": totals["negativeActions"],
            "dismissed": totals["dismissed"],
            "unengaged": unengaged_count,
            "suppressed": totals["suppressed"],
            "resulting_playback": totals["resulting_playback"],
            "resulting_qualified_watch": totals["resulting_qualified_watch"],
            "return_watch": totals["return_watch"],
            "joinedInstanceCount": len(joined_instances),
        },
        "reconciliation": {
            "countingUnit": "deduplicated_notification_events",
            "instanceJoinUsed": len(joined_instances) > 0,
            "globalSuppressed": totals["suppressed"],
            "domainSuppressedSum": domain_suppressed_sum,
            "reconciled": totals["suppressed"] == domain_suppressed_sum,
            "funnelMonotonic": (
                totals["evaluated"] >= totals["eligible"]
                and totals["eligible"] >= totals["posted"]
            ),
            "directPostedWithoutEval": max(0, totals["posted"] - totals["eligible"]),
        },
        "effectivePolicy": effective_policy,
        "telemetryCapabilities": {
            "deliveryMechanism": "local_android_only",
            "pushProviderConfigured": False,
            "evaluatedEmitted": True,
            "evaluatedObserved": bool(totals["evaluated"] > 0),
            "scheduledEmitted": True,
            "tier1RemindersReportedOnPost": True,
            "instanceAttributionSupported": True,
            "deferredEmitted": True,
            "collectionsImplemented": False,
            "postedSemantics": "client_reported_local_notify",
            "osPostAttentionNote": _ATTENTION_NOTE,
        },
        "byDomain": by_domain,
        "byCategory": by_category[:25],
        "byTier": by_tier,
        "byPolicyVersion": by_policy_version,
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
        self._instances: Dict[str, Dict[str, Any]] = {}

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

                dk = ev.localDay or _day_key(effective_ts)
                bucket = self._daily_docs.setdefault(dk, _new_day_bucket())
                action_clean = (ev.actionType or "").strip().lower()
                is_negative_action = ev.outcome == "actioned" and action_clean == "not_interested"
                is_non_positive_action = ev.outcome == "actioned" and action_clean in NON_POSITIVE_ACTION_TYPES
                is_positive_action = ev.outcome == "actioned" and not is_non_positive_action
                bucket["eventsCount"] += 1
                bucket[ev.outcome] = int(bucket.get(ev.outcome, 0) or 0) + 1
                if is_negative_action:
                    bucket["negativeActions"] = int(bucket.get("negativeActions", 0) or 0) + 1
                if is_non_positive_action:
                    bucket["nonPositiveActions"] = int(bucket.get("nonPositiveActions", 0) or 0) + 1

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
                if is_non_positive_action:
                    dom_entry["nonPositiveActions"] = int(dom_entry.get("nonPositiveActions", 0) or 0) + 1

                cat_entry = bucket["categories"].setdefault(ev.category, {"domain": ev.domain})
                cat_entry["domain"] = ev.domain
                cat_entry[ev.outcome] = int(cat_entry.get(ev.outcome, 0) or 0) + 1
                if is_negative_action:
                    cat_entry["negativeActions"] = int(cat_entry.get("negativeActions", 0) or 0) + 1
                if is_non_positive_action:
                    cat_entry["nonPositiveActions"] = int(cat_entry.get("nonPositiveActions", 0) or 0) + 1

                tier_entry = bucket["tiers"].setdefault(f"tier_{ev.tier}", {})
                tier_entry[ev.outcome] = int(tier_entry.get(ev.outcome, 0) or 0) + 1
                if is_negative_action:
                    tier_entry["negativeActions"] = int(tier_entry.get("negativeActions", 0) or 0) + 1
                if is_non_positive_action:
                    tier_entry["nonPositiveActions"] = int(tier_entry.get("nonPositiveActions", 0) or 0) + 1

                pv_key = (ev.policyVersion or "").strip() or MISSING_POLICY_VERSION_KEY
                pv_entry = bucket["policyVersions"].setdefault(pv_key, {})
                pv_entry[ev.outcome] = int(pv_entry.get(ev.outcome, 0) or 0) + 1
                if is_non_positive_action:
                    pv_entry["nonPositiveActions"] = int(pv_entry.get("nonPositiveActions", 0) or 0) + 1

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
                    if is_non_positive_action:
                        h_entry["nonPositiveActions"] = int(h_entry.get("nonPositiveActions", 0) or 0) + 1

                if ev.notificationInstanceId:
                    inst = self._instances.setdefault(ev.notificationInstanceId, {})
                    _apply_instance_event(inst, ev, dk, is_negative_action, is_positive_action)
                    if len(self._instances) > 50_000:
                        self._instances.pop(next(iter(self._instances)), None)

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
        tomorrow_utc = (now_dt + timedelta(days=1)).strftime("%Y-%m-%d")
        with self._lock:
            has_tomorrow = (
                bool(self._daily_docs.get(tomorrow_utc))
                or any(inst.get("localDay") == tomorrow_utc for inst in self._instances.values())
            )
            effective_days = [*day_keys, tomorrow_utc] if has_tomorrow else day_keys
            day_set = set(effective_days)
            docs_copy = {dk: copy.deepcopy(self._daily_docs.get(dk) or {}) for dk in effective_days}
            inst_copy = [
                copy.deepcopy(inst)
                for inst in self._instances.values()
                if inst.get("localDay") in day_set
            ]
        return _build_overview_from_daily_docs(
            range_key, effective_days, docs_copy, now_dt, policy_cfg=policy_cfg, instances=inst_copy
        )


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
                dk = ev.localDay or _day_key(effective_ts)
                day_acc = per_day.setdefault(dk, _new_day_bucket())
                action_clean = (ev.actionType or "").strip().lower()
                is_negative_action = ev.outcome == "actioned" and action_clean == "not_interested"
                is_non_positive_action = ev.outcome == "actioned" and action_clean in NON_POSITIVE_ACTION_TYPES
                is_positive_action = ev.outcome == "actioned" and not is_non_positive_action
                day_acc["eventsCount"] += 1
                day_acc[ev.outcome] = int(day_acc.get(ev.outcome, 0) or 0) + 1
                if is_negative_action:
                    day_acc["negativeActions"] += 1
                if is_non_positive_action:
                    day_acc["nonPositiveActions"] += 1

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
                if is_non_positive_action:
                    dom_entry["nonPositiveActions"] = int(dom_entry.get("nonPositiveActions", 0) or 0) + 1

                cat_entry = day_acc["categories"].setdefault(ev.category, {"domain": ev.domain})
                cat_entry["domain"] = ev.domain
                cat_entry[ev.outcome] = int(cat_entry.get(ev.outcome, 0) or 0) + 1
                if is_negative_action:
                    cat_entry["negativeActions"] = int(cat_entry.get("negativeActions", 0) or 0) + 1
                if is_non_positive_action:
                    cat_entry["nonPositiveActions"] = int(cat_entry.get("nonPositiveActions", 0) or 0) + 1

                tier_entry = day_acc["tiers"].setdefault(f"tier_{ev.tier}", {})
                tier_entry[ev.outcome] = int(tier_entry.get(ev.outcome, 0) or 0) + 1
                if is_negative_action:
                    tier_entry["negativeActions"] = int(tier_entry.get("negativeActions", 0) or 0) + 1
                if is_non_positive_action:
                    tier_entry["nonPositiveActions"] = int(tier_entry.get("nonPositiveActions", 0) or 0) + 1

                pv_key = (ev.policyVersion or "").strip() or MISSING_POLICY_VERSION_KEY
                pv_entry = day_acc["policyVersions"].setdefault(pv_key, {})
                pv_entry[ev.outcome] = int(pv_entry.get(ev.outcome, 0) or 0) + 1
                if is_non_positive_action:
                    pv_entry["nonPositiveActions"] = int(pv_entry.get("nonPositiveActions", 0) or 0) + 1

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
                    if is_non_positive_action:
                        h_entry["nonPositiveActions"] = int(h_entry.get("nonPositiveActions", 0) or 0) + 1

                if ev.notificationInstanceId:
                    inst = day_acc["instances"].setdefault(ev.notificationInstanceId, {})
                    _apply_instance_event(inst, ev, dk, is_negative_action, is_positive_action)

            if per_day:
                has_sqlite_instances = _ensure_notif_instances_table(db)
                payloads = {}
                markers = [(ref, {"createdAtMs": current_ms, "expireAt": expire_dt}) for _, _, ref in new_candidates]
                for dk, acc in per_day.items():
                    doc_payload: Dict[str, Any] = {
                        "date": dk,
                        "expireAt": expire_dt,
                        "eventsCount": increment(acc["eventsCount"]),
                        "relevanceSumScaled": increment(acc["relevanceSumScaled"]),
                        "relevanceCount": increment(acc["relevanceCount"]),
                        "fatigueSumScaled": increment(acc["fatigueSumScaled"]),
                        "fatigueCount": increment(acc["fatigueCount"]),
                    }
                    for key in ALL_OUTCOME_KEYS:
                        doc_payload[key] = increment(acc[key])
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
                    if acc["policyVersions"]:
                        doc_payload["policyVersions"] = {
                            pv: {k: increment(v) for k, v in stats.items()}
                            for pv, stats in acc["policyVersions"].items()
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
                    payloads[dk] = doc_payload

                def write_documents(writer: Any, inline_by_day: Dict[str, Dict[str, Any]]) -> None:
                    if use_atomic_batch:
                        for ref, marker in markers:
                            if hasattr(writer, "create"):
                                writer.create(ref, marker)
                            else:
                                writer.set(ref, marker)
                    for day, payload in payloads.items():
                        inline = inline_by_day.get(day)
                        if inline:
                            payload = {**payload, "instances": inline}
                        writer.set(daily_col.document(day), payload, merge=True)

                def write_firestore_instances(transaction: Any) -> None:
                    inline_by_day = {}
                    for day, acc in per_day.items():
                        if not acc["instances"]:
                            continue
                        snap = daily_col.document(day).get(transaction=transaction)
                        existing = (snap.to_dict() or {}).get("instances") or {} if snap.exists else {}
                        remaining = max(0, MAX_DAILY_INLINE_INSTANCES - len(existing))
                        kept = {}
                        for instance_id, patch in acc["instances"].items():
                            if instance_id in existing:
                                kept[instance_id] = patch
                            elif remaining:
                                kept[instance_id] = patch
                                remaining -= 1
                        inline_by_day[day] = kept
                    write_documents(transaction, inline_by_day)

                try:
                    if has_sqlite_instances:
                        with db.transaction() as transaction:
                            write_documents(transaction, {})
                            self._upsert_sqlite_instances(db.get_connection(), new_candidates, current_ms)
                    elif any(acc["instances"] for acc in per_day.values()):
                        transaction = db.transaction()
                        if hasattr(transaction, "run"):
                            transaction.run(write_firestore_instances)
                        else:
                            fb_firestore.transactional(write_firestore_instances)(transaction)
                    else:
                        batch = db.batch()
                        write_documents(batch, {})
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

    @staticmethod
    def _upsert_sqlite_instances(
        conn: Any,
        candidates: List[Tuple[NotificationEventInput, int, Any]],
        current_ms: int,
    ) -> None:
        inst_events = [(ev, ts) for ev, ts, _ in candidates if ev.notificationInstanceId]
        for ev, ts in inst_events:
            dk = ev.localDay or _day_key(ts)
            outcome_col = ev.outcome
            action_clean = (ev.actionType or "").strip().lower()
            is_neg_act = 1 if (ev.outcome == "actioned" and action_clean == "not_interested") else 0
            is_pos_act = 1 if (ev.outcome == "actioned" and action_clean not in NON_POSITIVE_ACTION_TYPES) else 0
            conn.execute(
                """
                INSERT INTO lb_notif_instances(
                    instance_id, local_day, category, domain,
                    policy_version, experiment_id, experiment_arm,
                    evaluated, eligible, suppressed, deferred, scheduled,
                    posted, opened, actioned, dismissed,
                    playback_started, qualified_watch, return_watch,
                    suppression_reason, positive_action, negative_action, updated_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(instance_id) DO UPDATE SET
                    category = COALESCE(NULLIF(excluded.category, ''), lb_notif_instances.category),
                    domain = COALESCE(NULLIF(excluded.domain, ''), lb_notif_instances.domain),
                    policy_version = COALESCE(NULLIF(excluded.policy_version, ''), lb_notif_instances.policy_version),
                    experiment_id = COALESCE(NULLIF(excluded.experiment_id, ''), lb_notif_instances.experiment_id),
                    experiment_arm = COALESCE(NULLIF(excluded.experiment_arm, ''), lb_notif_instances.experiment_arm),
                    evaluated = MAX(lb_notif_instances.evaluated, excluded.evaluated),
                    eligible = MAX(lb_notif_instances.eligible, excluded.eligible),
                    suppressed = MAX(lb_notif_instances.suppressed, excluded.suppressed),
                    deferred = MAX(lb_notif_instances.deferred, excluded.deferred),
                    scheduled = MAX(lb_notif_instances.scheduled, excluded.scheduled),
                    posted = MAX(lb_notif_instances.posted, excluded.posted),
                    opened = MAX(lb_notif_instances.opened, excluded.opened),
                    actioned = MAX(lb_notif_instances.actioned, excluded.actioned),
                    dismissed = MAX(lb_notif_instances.dismissed, excluded.dismissed),
                    playback_started = MAX(lb_notif_instances.playback_started, excluded.playback_started),
                    qualified_watch = MAX(lb_notif_instances.qualified_watch, excluded.qualified_watch),
                    return_watch = MAX(lb_notif_instances.return_watch, excluded.return_watch),
                    suppression_reason = COALESCE(NULLIF(excluded.suppression_reason, ''), lb_notif_instances.suppression_reason),
                    positive_action = MAX(lb_notif_instances.positive_action, excluded.positive_action),
                    negative_action = MAX(lb_notif_instances.negative_action, excluded.negative_action),
                    updated_at_ms = excluded.updated_at_ms
                """,
                (
                    ev.notificationInstanceId,
                    dk,
                    ev.category,
                    ev.domain,
                    ev.policyVersion or "",
                    ev.experimentId or "",
                    ev.experimentArm or "",
                    1 if outcome_col == "evaluated" else 0,
                    1 if outcome_col == "eligible" else 0,
                    1 if outcome_col == "suppressed" else 0,
                    1 if outcome_col == "deferred" else 0,
                    1 if outcome_col == "scheduled" else 0,
                    1 if outcome_col == "posted" else 0,
                    1 if outcome_col == "opened" else 0,
                    1 if outcome_col == "actioned" else 0,
                    1 if outcome_col == "dismissed" else 0,
                    1 if outcome_col == "resulting_playback" else 0,
                    1 if outcome_col == "resulting_qualified_watch" else 0,
                    1 if outcome_col == "return_watch" else 0,
                    ev.suppressionReason or None,
                    is_pos_act,
                    is_neg_act,
                    current_ms,
                ),
            )

    @staticmethod
    def _load_sqlite_instances(db: Any, day_keys: List[str]) -> List[Dict[str, Any]]:
        if not day_keys or not _ensure_notif_instances_table(db):
            return []
        conn = getattr(db, "_conn", None)
        lock = getattr(db, "_lock", None)
        if conn is None or lock is None:
            return []
        placeholders = ",".join("?" for _ in day_keys)
        with lock:
            rows = conn.execute(
                f"""
                SELECT instance_id, local_day, category, domain,
                       policy_version, experiment_id, experiment_arm,
                       evaluated, eligible, suppressed, deferred, scheduled,
                       posted, opened, actioned, dismissed,
                       playback_started, qualified_watch, return_watch,
                       suppression_reason, positive_action, negative_action
                FROM lb_notif_instances
                WHERE local_day IN ({placeholders})
                """,
                tuple(day_keys),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "instanceId": r[0],
                    "localDay": r[1],
                    "category": r[2],
                    "domain": r[3],
                    "policyVersion": r[4],
                    "experimentId": r[5],
                    "experimentArm": r[6],
                    "evaluated": r[7],
                    "eligible": r[8],
                    "suppressed": r[9],
                    "deferred": r[10],
                    "scheduled": r[11],
                    "posted": r[12],
                    "opened": r[13],
                    "actioned": r[14],
                    "dismissed": r[15],
                    "resulting_playback": r[16],
                    "resulting_qualified_watch": r[17],
                    "return_watch": r[18],
                    "suppressionReason": r[19],
                    "positive_actioned": r[20],
                    "negative_actioned": r[21],
                }
            )
        return out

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
                    out = copy.deepcopy(cached[0])
                    if policy_cfg is not None:
                        out["effectivePolicy"] = _build_effective_policy_dict(policy_cfg)
                    return out

        with self._overview_lock:
            load_generation = self._cache_generation

        current_ms = now_ms if now_ms is not None else _utc_now_ms()
        now_dt = datetime.fromtimestamp(current_ms / 1000.0, tz=timezone.utc)
        days_count = _range_days_count(range_key)
        day_keys = [
            (now_dt - timedelta(days=offset)).strftime("%Y-%m-%d")
            for offset in range(days_count - 1, -1, -1)
        ]
        tomorrow_utc = (now_dt + timedelta(days=1)).strftime("%Y-%m-%d")
        fetch_day_keys = [*day_keys, tomorrow_utc]

        try:
            db = self._get_client()
            daily_col = db.collection(f"{self._col_prefix}notification_daily")
            refs = [daily_col.document(dk) for dk in fetch_day_keys]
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

            sqlite_instances = self._load_sqlite_instances(db, fetch_day_keys)
            has_tomorrow = bool(docs_by_day.get(tomorrow_utc)) or any(
                inst.get("localDay") == tomorrow_utc for inst in sqlite_instances
            )
            effective_days = fetch_day_keys if has_tomorrow else day_keys
            result = _build_overview_from_daily_docs(
                range_key,
                effective_days,
                docs_by_day,
                now_dt,
                policy_cfg=policy_cfg,
                instances=sqlite_instances,
            )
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
