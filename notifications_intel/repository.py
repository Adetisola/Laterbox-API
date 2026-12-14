"""Privacy-safe Notification Intelligence aggregate storage and Control Centre overview queries."""

from __future__ import annotations

import copy
import logging
import os
import threading
import time
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Protocol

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
                "suppressed": 0,
            },
        )
        for outcome in ("evaluated", "scheduled", "posted", "opened", "dismissed", "actioned", "suppressed"):
            entry[outcome] += int(raw.get(outcome, 0) or 0)
        for f in extra_fields:
            if f in raw and raw[f]:
                entry[f] = raw[f]


class NotificationsRepositoryProtocol(Protocol):
    def ingest_events(self, events: List[NotificationEventInput], now_ms: Optional[int] = None) -> Dict[str, Any]: ...

    def get_overview(self, range_key: NotificationsRange = "7d", now_ms: Optional[int] = None) -> Dict[str, Any]: ...


def _build_overview_from_daily_docs(
    range_key: NotificationsRange,
    day_keys: List[str],
    docs_by_day: Dict[str, Dict[str, Any]],
    now_dt: datetime,
) -> Dict[str, Any]:
    totals = {
        "evaluated": 0,
        "scheduled": 0,
        "posted": 0,
        "opened": 0,
        "dismissed": 0,
        "actioned": 0,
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
        day_suppressed = int(doc.get("suppressed", 0) or 0)
        day_evaluated = int(doc.get("evaluated", 0) or 0)
        day_scheduled = int(doc.get("scheduled", 0) or 0)

        totals["evaluated"] += day_evaluated
        totals["scheduled"] += day_scheduled
        totals["posted"] += day_posted
        totals["opened"] += day_opened
        totals["dismissed"] += day_dismissed
        totals["actioned"] += day_actioned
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

    engaged = totals["opened"] + totals["actioned"]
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
        d_dismissed = int(stats.get("dismissed", 0) or 0)
        d_suppressed = int(stats.get("suppressed", 0) or 0)
        by_domain.append(
            {
                "domain": dom,
                "label": DOMAIN_LABELS.get(dom, dom.replace("_", " ").title()),
                "posted": d_posted,
                "opened": d_opened,
                "actioned": d_actioned,
                "dismissed": d_dismissed,
                "suppressed": d_suppressed,
                "openRate": _safe_rate(d_opened + d_actioned, d_posted),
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
        c_dismissed = int(stats.get("dismissed", 0) or 0)
        c_suppressed = int(stats.get("suppressed", 0) or 0)
        by_category.append(
            {
                "category": cat_key,
                "domain": stats.get("domain", "system"),
                "posted": c_posted,
                "opened": c_opened,
                "actioned": c_actioned,
                "dismissed": c_dismissed,
                "suppressed": c_suppressed,
                "openRate": _safe_rate(c_opened + c_actioned, c_posted),
                "dismissalRate": _safe_rate(c_dismissed, c_posted),
            }
        )

    suppression_breakdown = [
        {"reason": reason, "count": cnt}
        for reason, cnt in sorted(suppression_totals.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    hourly_performance: List[Dict[str, Any]] = []
    for hr in range(24):
        stats = hour_totals.get(f"{hr:02d}") or {}
        h_posted = int(stats.get("posted", 0) or 0)
        h_opened = int(stats.get("opened", 0) or 0)
        h_actioned = int(stats.get("actioned", 0) or 0)
        h_dismissed = int(stats.get("dismissed", 0) or 0)
        hourly_performance.append(
            {
                "hour": hr,
                "posted": h_posted,
                "opened": h_opened + h_actioned,
                "dismissed": h_dismissed,
                "openRate": _safe_rate(h_opened + h_actioned, h_posted),
            }
        )

    by_tier: List[Dict[str, Any]] = []
    for tier_num in (1, 2, 3):
        stats = tier_totals.get(f"tier_{tier_num}") or {}
        t_posted = int(stats.get("posted", 0) or 0)
        t_opened = int(stats.get("opened", 0) or 0)
        t_actioned = int(stats.get("actioned", 0) or 0)
        t_dismissed = int(stats.get("dismissed", 0) or 0)
        t_suppressed = int(stats.get("suppressed", 0) or 0)
        by_tier.append(
            {
                "tier": tier_num,
                "posted": t_posted,
                "opened": t_opened + t_actioned,
                "dismissed": t_dismissed,
                "suppressed": t_suppressed,
                "openRate": _safe_rate(t_opened + t_actioned, t_posted),
            }
        )

    avg_relevance = round((relevance_sum_scaled / 1000.0) / relevance_count, 3) if relevance_count > 0 else None
    avg_fatigue = round((fatigue_sum_scaled / 1000.0) / fatigue_count, 3) if fatigue_count > 0 else None

    domain_suppressed_sum = sum(int(d.get("suppressed", 0) or 0) for d in by_domain)
    unengaged_count = max(0, totals["posted"] - totals["opened"] - totals["actioned"] - totals["dismissed"])

    return {
        "range": range_key,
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
            "dailyMoviesTvCap": 2,
            "dailyInboxCap": 2,
            "globalAntiBurstSeconds": 7200,
            "moviesSpacingSeconds": 14400,
            "inboxSpacingSeconds": 21600,
            "sameTitleCooldownSeconds": 64800,
            "minRelevanceThreshold": 0.42,
            "fatigueCooldownMultiplier": 1.25,
        },
        "byDomain": by_domain,
        "byCategory": by_category[:25],
        "byTier": by_tier,
        "suppressionBreakdown": suppression_breakdown,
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
                bucket["eventsCount"] += 1
                bucket[ev.outcome] = int(bucket.get(ev.outcome, 0) or 0) + 1

                if ev.relevanceScore is not None:
                    bucket["relevanceSumScaled"] += int(round(ev.relevanceScore * 1000))
                    bucket["relevanceCount"] += 1
                if ev.fatigueScore is not None:
                    bucket["fatigueSumScaled"] += int(round(ev.fatigueScore * 1000))
                    bucket["fatigueCount"] += 1

                dom_entry = bucket["domains"].setdefault(ev.domain, {})
                dom_entry[ev.outcome] = int(dom_entry.get(ev.outcome, 0) or 0) + 1

                cat_entry = bucket["categories"].setdefault(ev.category, {"domain": ev.domain})
                cat_entry["domain"] = ev.domain
                cat_entry[ev.outcome] = int(cat_entry.get(ev.outcome, 0) or 0) + 1

                tier_entry = bucket["tiers"].setdefault(f"tier_{ev.tier}", {})
                tier_entry[ev.outcome] = int(tier_entry.get(ev.outcome, 0) or 0) + 1

                if ev.outcome == "suppressed" and ev.suppressionReason:
                    bucket["suppressions"][ev.suppressionReason] = (
                        int(bucket["suppressions"].get(ev.suppressionReason, 0) or 0) + 1
                    )

                if ev.localHour is not None:
                    h_key = f"{ev.localHour:02d}"
                    h_entry = bucket["hours"].setdefault(h_key, {})
                    h_entry[ev.outcome] = int(h_entry.get(ev.outcome, 0) or 0) + 1

                accepted += 1

        return {"acceptedCount": accepted, "skippedDuplicates": skipped}

    def get_overview(self, range_key: NotificationsRange = "7d", now_ms: Optional[int] = None) -> Dict[str, Any]:
        current_ms = now_ms if now_ms is not None else _utc_now_ms()
        now_dt = datetime.fromtimestamp(current_ms / 1000.0, tz=timezone.utc)
        days_count = _range_days_count(range_key)
        day_keys = [
            (now_dt - timedelta(days=offset)).strftime("%Y-%m-%d")
            for offset in range(days_count - 1, -1, -1)
        ]
        with self._lock:
            docs_copy = {dk: copy.deepcopy(self._daily_docs.get(dk) or {}) for dk in day_keys}
        return _build_overview_from_daily_docs(range_key, day_keys, docs_copy, now_dt)


def _is_quota_or_rate_error(exc: Exception) -> bool:
    name = type(exc).__name__
    msg = str(exc).lower()
    return name in ("ResourceExhausted", "TooManyRequests") or "quota" in msg or "429" in msg


class FirestoreNotificationsRepository:
    def __init__(self, *, client: Optional[Any] = None) -> None:
        self._client = client
        self._cached_db_id: Optional[str] = None
        self._lock = threading.Lock()
        self._seen_cache: "OrderedDict[str, int]" = OrderedDict()
        self._overview_lock = threading.Lock()
        self._overview_cache: Dict[str, tuple[Dict[str, Any], float]] = {}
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

        dedup_col = db.collection("notification_events_dedup")
        daily_col = db.collection("notification_daily")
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
        if use_atomic_batch:
            refs = [ref for _, _, ref in candidates]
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
            for ev, effective_ts, dedup_ref in candidates:
                if ev.eventId in existing_ids:
                    with self._lock:
                        self._record_seen_locked(ev.eventId, current_ms)
                    skipped += 1
                    continue
                new_candidates.append((ev, effective_ts, dedup_ref))
        else:
            for ev, effective_ts, dedup_ref in candidates:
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
            day_acc["eventsCount"] += 1
            day_acc[ev.outcome] += 1

            if ev.relevanceScore is not None:
                day_acc["relevanceSumScaled"] += int(round(ev.relevanceScore * 1000))
                day_acc["relevanceCount"] += 1
            if ev.fatigueScore is not None:
                day_acc["fatigueSumScaled"] += int(round(ev.fatigueScore * 1000))
                day_acc["fatigueCount"] += 1

            dom_entry = day_acc["domains"].setdefault(ev.domain, {})
            dom_entry[ev.outcome] = int(dom_entry.get(ev.outcome, 0) or 0) + 1

            cat_entry = day_acc["categories"].setdefault(ev.category, {"domain": ev.domain})
            cat_entry["domain"] = ev.domain
            cat_entry[ev.outcome] = int(cat_entry.get(ev.outcome, 0) or 0) + 1

            tier_entry = day_acc["tiers"].setdefault(f"tier_{ev.tier}", {})
            tier_entry[ev.outcome] = int(tier_entry.get(ev.outcome, 0) or 0) + 1

            if ev.outcome == "suppressed" and ev.suppressionReason:
                day_acc["suppressions"][ev.suppressionReason] = (
                    int(day_acc["suppressions"].get(ev.suppressionReason, 0) or 0) + 1
                )

            if ev.localHour is not None:
                h_key = f"{ev.localHour:02d}"
                h_entry = day_acc["hours"].setdefault(h_key, {})
                h_entry[ev.outcome] = int(h_entry.get(ev.outcome, 0) or 0) + 1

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
            except Exception:
                # Best-effort rollback for fallback path where markers were created eagerly.
                for ref in eager_created_refs:
                    try:
                        if hasattr(ref, "delete"):
                            ref.delete()
                    except Exception:
                        pass
                raise

        with self._lock:
            for ev, _, _ in new_candidates:
                self._record_seen_locked(ev.eventId, current_ms)
        accepted = len(new_candidates)

        return {"acceptedCount": accepted, "skippedDuplicates": skipped}

    def get_overview(self, range_key: NotificationsRange = "7d", now_ms: Optional[int] = None) -> Dict[str, Any]:
        if now_ms is None:
            with self._overview_lock:
                cached = self._overview_cache.get(str(range_key))
                if cached and cached[1] > time.monotonic():
                    return copy.deepcopy(cached[0])

        current_ms = now_ms if now_ms is not None else _utc_now_ms()
        now_dt = datetime.fromtimestamp(current_ms / 1000.0, tz=timezone.utc)
        days_count = _range_days_count(range_key)
        day_keys = [
            (now_dt - timedelta(days=offset)).strftime("%Y-%m-%d")
            for offset in range(days_count - 1, -1, -1)
        ]

        db = self._get_client()
        daily_col = db.collection("notification_daily")
        refs = [daily_col.document(dk) for dk in day_keys]
        docs_by_day: Dict[str, Dict[str, Any]] = {}
        for snap in db.get_all(refs):
            if snap.exists:
                data = snap.to_dict() or {}
                docs_by_day[snap.id] = data

        result = _build_overview_from_daily_docs(range_key, day_keys, docs_by_day, now_dt)
        if now_ms is None:
            ttl_sec = max(
                10.0,
                float(os.environ.get("LATERBOX_NOTIF_OVERVIEW_CACHE_TTL_SEC", "600.0") or 600.0),
            )
            with self._overview_lock:
                self._overview_cache[str(range_key)] = (copy.deepcopy(result), time.monotonic() + ttl_sec)
        return result


_repo_lock = threading.Lock()
_notifications_repo: Optional[NotificationsRepositoryProtocol] = None


def set_notifications_repository_for_testing(repo: Optional[NotificationsRepositoryProtocol]) -> None:
    global _notifications_repo
    with _repo_lock:
        _notifications_repo = repo


def get_notifications_repository() -> NotificationsRepositoryProtocol:
    global _notifications_repo
    with _repo_lock:
        if _notifications_repo is not None:
            return _notifications_repo
        has_creds = bool(
            os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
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
