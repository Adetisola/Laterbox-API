"""Tests for Notification Intelligence granular suppressions, actionType, and funnel reconciliation."""

from notifications_intel.models import NotificationEventInput
from notifications_intel.repository import InMemoryNotificationsRepository


def test_notifications_intel_reconciles_global_and_domain_suppressions_and_granular_reasons():
    repo = InMemoryNotificationsRepository()
    now_ms = 1_765_324_800_000  # 2025-12-10T00:00:00Z

    events = [
        NotificationEventInput(
            eventId="ev_mov_1",
            installId="inst_1",
            timestampMs=now_ms,
            domain="movies_tv",
            category="movies_continue_watching",
            tier=3,
            outcome="posted",
            localHour=19,
            relevanceScore=0.82,
        ),
        NotificationEventInput(
            eventId="ev_mov_2",
            installId="inst_1",
            timestampMs=now_ms,
            domain="movies_tv",
            category="movies_continue_watching",
            tier=3,
            outcome="actioned",
            actionType="play",
            localHour=19,
        ),
        NotificationEventInput(
            eventId="ev_mov_3",
            installId="inst_1",
            timestampMs=now_ms,
            domain="movies_tv",
            category="movies_discovery",
            tier=3,
            outcome="suppressed",
            suppressionReason="category_daily_cap",
            localHour=20,
        ),
        NotificationEventInput(
            eventId="ev_inbox_1",
            installId="inst_1",
            timestampMs=now_ms,
            domain="inbox",
            category="contextual_summary",
            tier=3,
            outcome="suppressed",
            suppressionReason="os_permission_denied",
            localHour=10,
        ),
        NotificationEventInput(
            eventId="ev_inbox_2",
            installId="inst_1",
            timestampMs=now_ms,
            domain="inbox",
            category="helpful_tip",
            tier=3,
            outcome="suppressed",
            suppressionReason="channel_disabled",
            localHour=11,
        ),
    ]

    ingest = repo.ingest_events(events, now_ms=now_ms)
    assert ingest["acceptedCount"] == 5
    assert ingest["skippedDuplicates"] == 0

    overview = repo.get_overview(range_key="7d", now_ms=now_ms)
    assert overview["totals"]["posted"] == 1
    assert overview["totals"]["actioned"] == 1
    assert overview["totals"]["suppressed"] == 3
    assert overview["funnel"]["posted"] == 1
    assert overview["funnel"]["actioned"] == 1
    assert overview["funnel"]["suppressed"] == 3
    assert overview["reconciliation"]["globalSuppressed"] == 3
    assert overview["reconciliation"]["domainSuppressedSum"] == 3
    assert overview["reconciliation"]["reconciled"] is True
    assert overview["effectivePolicy"]["independentCategoryBudgets"] is True
    assert overview["effectivePolicy"]["globalAntiBurstSeconds"] == 7200
