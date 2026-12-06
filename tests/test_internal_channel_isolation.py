from types import SimpleNamespace
from analytics.routes import _is_non_public_debug_client, post_analytics_ingest
from notifications_intel.routes import post_notification_events


def _fake_request(headers: dict[str, str]):
    return SimpleNamespace(headers=headers)


def test_is_non_public_debug_client_detection(monkeypatch):
    monkeypatch.delenv("LATERBOX_ALLOW_INTERNAL_ANALYTICS", raising=False)
    assert _is_non_public_debug_client(_fake_request({"x-laterbox-channel": "internal"})) is True
    assert _is_non_public_debug_client(_fake_request({"x-laterbox-channel": "staging"})) is True
    assert _is_non_public_debug_client(_fake_request({"x-laterbox-package": "com.laterbox.app.debug"})) is True
    assert _is_non_public_debug_client(_fake_request({"x-laterbox-channel": "public", "x-laterbox-package": "com.laterbox.app"})) is False

    monkeypatch.setenv("LATERBOX_ALLOW_INTERNAL_ANALYTICS", "true")
    assert _is_non_public_debug_client(_fake_request({"x-laterbox-channel": "internal"})) is False


def test_analytics_ingest_skips_internal_channel(monkeypatch):
    monkeypatch.delenv("LATERBOX_ALLOW_INTERNAL_ANALYTICS", raising=False)
    res = post_analytics_ingest(
        SimpleNamespace(events=[{"eventName": "app_open"}]),
        _fake_request({"x-laterbox-channel": "internal", "x-laterbox-package": "com.laterbox.app.debug"}),
    )
    assert res["ignored"] is True
    assert res["reason"] == "non_public_channel"
    assert res["acceptedCount"] == 0


def test_notification_events_skips_internal_channel(monkeypatch):
    monkeypatch.delenv("LATERBOX_ALLOW_INTERNAL_ANALYTICS", raising=False)
    res = post_notification_events(
        SimpleNamespace(events=[{"eventType": "delivered"}]),
        _fake_request({"x-laterbox-channel": "internal", "x-laterbox-package": "com.laterbox.app.debug"}),
    )
    assert res["ignored"] is True
    assert res["reason"] == "non_public_channel"
    assert res["acceptedCount"] == 0
