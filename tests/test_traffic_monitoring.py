"""Comprehensive tests for backend HTTP traffic monitoring (classifier, store, middleware, admin endpoint)."""

from __future__ import annotations

from datetime import datetime, timezone
import sqlite3
from unittest.mock import MagicMock, patch

from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
import pytest

from traffic.classifier import classify_request, resolve_deployment_environment
from traffic.models import SERVICE_DEF_BY_ID
from traffic.store import TrafficStore, set_traffic_store_for_testing


# ---------------------------------------------------------------------------
# 1-3. Classification registry tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method,path,expected_kind,expected_id",
    [
        # Root info page is not a product discovery endpoint; keep visible under unclassified
        ("GET", "/", "product", "other_unclassified"),
        # Discovery & Catalogue
        ("GET", "/home", "product", "discovery_catalogue"),
        ("GET", "/search?q=inception&page=1", "product", "discovery_catalogue"),
        ("GET", "/search/suggest?q=bat", "product", "discovery_catalogue"),
        ("GET", "/detail/1234567890", "product", "discovery_catalogue"),
        ("GET", "/share/v1/title/abc123", "product", "discovery_catalogue"),
        ("GET", "/movies", "product", "discovery_catalogue"),
        ("POST", "/movies/metadata/runtimes", "product", "discovery_catalogue"),
        ("GET", "/tv-series", "product", "discovery_catalogue"),
        ("GET", "/episodes/sub_99", "product", "discovery_catalogue"),
        ("GET", "/episodes/sub_99/sizes", "product", "discovery_catalogue"),
        ("GET", "/episodes/sub_99/metadata", "product", "discovery_catalogue"),
        ("GET", "/staff/staff_42/titles", "product", "discovery_catalogue"),
        # Streaming Resolution (distinct from Downloads)
        ("GET", "/api/stream/sub_99?se=1&ep=2", "product", "streaming_resolution"),
        ("GET", "/api/stream/sub_99/captions", "product", "streaming_resolution"),
        ("GET", "/api/segments/sub_99", "product", "streaming_resolution"),
        # Assistant & AI
        ("POST", "/ai/v1/chat/stream", "product", "assistant_ai"),
        ("POST", "/ai/v1/digest", "product", "assistant_ai"),
        ("POST", "/ai/v1/transcribe", "product", "assistant_ai"),
        ("POST", "/ai/v1/titles/generate", "product", "assistant_ai"),
        ("GET", "/ai/v1/capabilities/manifest", "product", "assistant_ai"),
        ("POST", "/api/assistant/tts", "product", "assistant_ai"),
        # Experience Intelligence
        ("POST", "/ei/v2/signals/batch", "product", "experience_intelligence"),
        ("GET", "/ei/v2/recommendations", "product", "experience_intelligence"),
        ("POST", "/ei/v3/compose", "product", "experience_intelligence"),
        ("POST", "/ei/v3/ingest", "product", "experience_intelligence"),
        ("GET", "/ei/v3/understanding", "product", "experience_intelligence"),
        # Inbox & Resolvers (including Instagram endpoint — NOT Downloads service)
        ("POST", "/api/inbox/resolve/twitter", "product", "inbox_resolvers"),
        ("POST", "/api/inbox/resolve/instagram", "product", "inbox_resolvers"),
        ("POST", "/api/inbox/download/instagram", "product", "inbox_resolvers"),
        ("POST", "/api/inbox/resolve/spotify", "product", "inbox_resolvers"),
        # Notifications
        ("POST", "/notifications/v1/events", "product", "notifications"),
        # App Core & Configuration (non-admin)
        ("GET", "/config/v1/published", "product", "app_core_config"),
        ("GET", "/config/v1/notices", "product", "app_core_config"),
        ("GET", "/config/v1/stream", "product", "app_core_config"),
        ("GET", "/config/v1/capabilities", "product", "app_core_config"),
        ("GET", "/config/v1/assets/asset_1", "product", "app_core_config"),
        ("GET", "/notices", "product", "app_core_config"),
        ("GET", "/updates/laterbox/latest", "product", "app_core_config"),
        ("GET", "/updates/laterbox/assets/123/download-url", "product", "app_core_config"),
        # Analytics & Telemetry
        ("POST", "/analytics/v1/ingest", "product", "analytics_telemetry"),
        # Unknown product routes stay visible
        ("GET", "/some-future-feature/items/999", "product", "other_unclassified"),
        ("GET", "/wp-login.php", "product", "other_unclassified"),
        # Excluded internal / operational traffic
        ("GET", "/health", "excluded", "health"),
        ("GET", "/ai/v1/health", "excluded", "health"),
        ("GET", "/config/v1/admin/overview", "excluded", "admin"),
        ("GET", "/config/v1/admin/traffic/overview", "excluded", "admin"),
        ("POST", "/config/v1/admin/publish", "excluded", "admin"),
        ("GET", "/ei/v3/admin/catalog/status", "excluded", "admin"),
        ("GET", "/diagnostics/egress", "excluded", "admin"),
        ("POST", "/updates/laterbox/cache/invalidate", "excluded", "admin"),
        ("POST", "/ei/v3/internal/cron", "excluded", "internal_cron"),
        ("POST", "/config/v1/admin/status/internal-tick", "excluded", "internal_cron"),
        ("GET", "/docs", "excluded", "docs_preflight"),
        ("GET", "/openapi.json", "excluded", "docs_preflight"),
        ("OPTIONS", "/movies", "excluded", "docs_preflight"),
    ],
)
def test_route_classification_taxonomy(method, path, expected_kind, expected_id):
    res = classify_request(method, path)
    assert res.kind == expected_kind
    assert res.category_id == expected_id
    if expected_kind == "product":
        assert expected_id in SERVICE_DEF_BY_ID


def test_environment_resolution_ignores_prefix_when_explicit_env_set(monkeypatch):
    monkeypatch.setenv("LATERBOX_ENVIRONMENT", "staging")
    monkeypatch.setenv("LATERBOX_FIRESTORE_COLLECTION_PREFIX", "laterbox")
    assert resolve_deployment_environment() == "staging"

    monkeypatch.setenv("LATERBOX_ENVIRONMENT", "prod")
    assert resolve_deployment_environment() == "production"

    monkeypatch.delenv("LATERBOX_ENVIRONMENT", raising=False)
    monkeypatch.delenv("LATERBOX_ENV", raising=False)
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setenv("LATERBOX_FIRESTORE_COLLECTION_PREFIX", "laterbox_staging")
    assert resolve_deployment_environment() == "staging"


# ---------------------------------------------------------------------------
# 4-13. Store aggregation, multi-worker WAL, isolation, retention, privacy, fail-open
# ---------------------------------------------------------------------------


def test_store_multi_worker_aggregation_isolation_and_privacy(tmp_path):
    db_file = str(tmp_path / "shared-traffic.db")
    base_ms = int(datetime(2026, 12, 19, 14, 30, 0, tzinfo=timezone.utc).timestamp() * 1000)

    # Simulate two separate Uvicorn worker processes writing to the same SQLite WAL file
    prod_w1 = TrafficStore(
        db_path=db_file,
        environment="production",
        enable_background_thread=False,
        clock_ms=lambda: base_ms,
    )
    prod_w2 = TrafficStore(
        db_path=db_file,
        environment="production",
        enable_background_thread=False,
        clock_ms=lambda: base_ms,
    )
    staging_w1 = TrafficStore(
        db_path=db_file,
        environment="staging",
        enable_background_thread=False,
        clock_ms=lambda: base_ms,
    )

    # Record sensitive query strings / IDs to verify zero PII reaches SQLite
    prod_w1.record_request(method="GET", path="/search?q=secret_user_query&token=abc123", status_code=200, latency_ms=42.5, timestamp_ms=base_ms)
    prod_w1.record_request(method="GET", path="/api/stream/movie_secret_id_999", status_code=502, latency_ms=1200.0, timestamp_ms=base_ms)
    prod_w1.record_request(method="GET", path="/health", status_code=200, latency_ms=2.0, timestamp_ms=base_ms)
    prod_w2.record_request(method="GET", path="/detail/title_secret_888", status_code=404, latency_ms=88.0, timestamp_ms=base_ms)
    prod_w2.record_request(method="GET", path="/unknown/path/with/user_12345", status_code=404, latency_ms=15.0, timestamp_ms=base_ms)
    staging_w1.record_request(method="GET", path="/movies", status_code=200, latency_ms=30.0, timestamp_ms=base_ms)

    assert prod_w1.flush_local() == 3
    assert prod_w2.flush_local() == 2
    assert staging_w1.flush_local() == 1

    # Verify zero PII exists anywhere in the SQLite database file contents
    conn = sqlite3.connect(db_file)
    all_rows_text = str(conn.execute("SELECT * FROM traffic_minute_buckets").fetchall())
    conn.close()
    for sensitive in ("secret_user_query", "abc123", "movie_secret_id_999", "title_secret_888", "user_12345"):
        assert sensitive not in all_rows_text

    prod_ov = prod_w1.get_overview(range_key="1h", environment="production", now_ms=base_ms + 1000)
    assert prod_ov["environment"] == "production"
    assert prod_ov["dataAvailable"] is True
    assert prod_ov["summary"]["totalRequests"] == 4  # /health excluded from product total
    assert prod_ov["summary"]["successfulRequests"] == 1
    assert prod_ov["summary"]["clientErrorRequests"] == 2
    assert prod_ov["summary"]["serverErrorRequests"] == 1
    assert prod_ov["summary"]["errorRatePercent"] == 75.0
    assert prod_ov["summary"]["excludedInternalRequests"] == 1
    assert prod_ov["statusBreakdown"] == {"2xx": 1, "3xx": 0, "4xx": 2, "5xx": 1}
    assert len(prod_ov["trend"]) == 60

    by_svc = {s["serviceId"]: s for s in prod_ov["services"]}
    assert by_svc["discovery_catalogue"]["requests"] == 2
    assert by_svc["streaming_resolution"]["requests"] == 1
    assert by_svc["streaming_resolution"]["serverErrorCount"] == 1
    assert by_svc["other_unclassified"]["requests"] == 1
    assert "downloads" not in by_svc

    # Staging remains strictly isolated from production
    staging_ov = staging_w1.get_overview(range_key="1h", environment="staging", now_ms=base_ms + 1000)
    assert staging_ov["environment"] == "staging"
    assert staging_ov["summary"]["totalRequests"] == 1
    assert staging_ov["summary"]["errorRequests"] == 0


def test_store_range_bucketing_and_retention_cleanup(tmp_path):
    db_file = str(tmp_path / "retention.db")
    now_ms = int(datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    old_ms = now_ms - 35 * 86_400_000
    recent_ms = now_ms - 2 * 3_600_000

    store = TrafficStore(db_path=db_file, environment="production", enable_background_thread=False, clock_ms=lambda: now_ms)
    store.record_request(method="GET", path="/movies", status_code=200, latency_ms=25.0, timestamp_ms=old_ms)
    store.record_request(method="GET", path="/movies", status_code=200, latency_ms=35.0, timestamp_ms=recent_ms)
    store.flush_local()

    deleted = store.cleanup_expired(now_ms=now_ms)
    assert deleted == 1

    ov_1h = store.get_overview(range_key="1h", now_ms=now_ms)
    ov_24h = store.get_overview(range_key="24h", now_ms=now_ms)
    ov_7d = store.get_overview(range_key="7d", now_ms=now_ms)
    ov_30d = store.get_overview(range_key="30d", now_ms=now_ms)
    assert len(ov_1h["trend"]) == 60
    assert len(ov_24h["trend"]) == 288
    assert len(ov_7d["trend"]) == 168
    assert len(ov_30d["trend"]) == 720
    assert ov_1h["summary"]["totalRequests"] == 0
    assert ov_24h["summary"]["totalRequests"] == 1
    assert ov_30d["summary"]["totalRequests"] == 1


def test_store_firestore_hybrid_flush_and_remote_env_read(tmp_path):
    """Verifies disjoint lifecycle M -> P -> C (zero double-counting) and remote staging reads."""
    fs_docs: dict[str, dict[str, dict]] = {}

    class FakeSnap:
        def __init__(self, doc_id: str, data: dict | None):
            self.id = doc_id
            self._data = data
            self.exists = data is not None

        def to_dict(self):
            return dict(self._data) if self._data is not None else None

    def _deep_merge(dst: dict, src: dict):
        for k, v in src.items():
            if isinstance(v, dict):
                dst.setdefault(k, {})
                _deep_merge(dst[k], v)
            else:
                raw = getattr(v, "value", v)
                if type(v).__name__ == "Increment":
                    dst[k] = dst.get(k, 0) + raw
                elif type(v).__name__ == "Maximum":
                    dst[k] = max(dst.get(k, 0), raw)
                else:
                    dst[k] = v

    class FakeDocRef:
        def __init__(self, col: str, doc_id: str):
            self.col = col
            self.id = doc_id

        def get(self):
            return FakeSnap(self.id, fs_docs.get(self.col, {}).get(self.id))

    class FakeBatch:
        def __init__(self):
            self.ops = []

        def set(self, ref: FakeDocRef, payload: dict, merge: bool = False):
            self.ops.append((ref, payload, merge))

        def commit(self):
            for ref, payload, merge in self.ops:
                col_map = fs_docs.setdefault(ref.col, {})
                if merge and ref.id in col_map:
                    _deep_merge(col_map[ref.id], payload)
                else:
                    target: dict = {}
                    _deep_merge(target, payload)
                    col_map[ref.id] = target

    class FakeCol:
        def __init__(self, name: str):
            self.name = name

        def document(self, doc_id: str):
            return FakeDocRef(self.name, doc_id)

    class FakeDb:
        def collection(self, name: str):
            return FakeCol(name)

        def batch(self):
            return FakeBatch()

        def get_all(self, refs):
            return [r.get() for r in refs]

    now_ms = int(datetime(2026, 12, 19, 15, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    fake_db = FakeDb()

    prod_store = TrafficStore(
        db_path=str(tmp_path / "prod.db"),
        environment="production",
        enable_background_thread=False,
        firestore_db_factory=lambda: fake_db,
        clock_ms=lambda: now_ms,
    )
    staging_store = TrafficStore(
        db_path=str(tmp_path / "staging.db"),
        environment="staging",
        enable_background_thread=False,
        firestore_db_factory=lambda: fake_db,
        clock_ms=lambda: now_ms,
    )

    prod_store.record_request(method="GET", path="/home", status_code=200, latency_ms=50.0, timestamp_ms=now_ms)
    prod_store.flush_local()
    assert prod_store.flush_cloud_if_leader(force=True) is True

    # Add one more request still buffered in memory (M) and one flushed to pending (P)
    prod_store.record_request(method="GET", path="/movies", status_code=200, latency_ms=60.0, timestamp_ms=now_ms)
    prod_store.flush_local()
    prod_store.record_request(method="GET", path="/tv-series", status_code=201, latency_ms=70.0, timestamp_ms=now_ms)

    # Disjoint C (1) + P (1) + M (1) == exactly 3 (zero double-counting!)
    ov_prod = prod_store.get_overview(range_key="1h", environment="production", now_ms=now_ms + 500)
    assert ov_prod["storageMode"] == "firestore_hybrid"
    assert ov_prod["summary"]["totalRequests"] == 3

    # Flush staging traffic to Firestore and verify prod Control Centre reads staging remotely
    staging_store.record_request(method="POST", path="/ai/v1/digest", status_code=200, latency_ms=200.0, timestamp_ms=now_ms)
    staging_store.flush_local()
    assert staging_store.flush_cloud_if_leader(force=True) is True

    ov_staging_from_prod = prod_store.get_overview(range_key="1h", environment="staging", now_ms=now_ms + 500)
    assert ov_staging_from_prod["storageMode"] == "firestore_remote"
    assert ov_staging_from_prod["environment"] == "staging"
    assert ov_staging_from_prod["summary"]["totalRequests"] == 1
    assert {s["serviceId"]: s["requests"] for s in ov_staging_from_prod["services"]}["assistant_ai"] == 1


def test_middleware_counts_once_including_streaming_maintenance_and_failures(tmp_path):
    import api

    test_store = TrafficStore(
        db_path=str(tmp_path / "mw.db"),
        environment="production",
        enable_background_thread=False,
    )
    set_traffic_store_for_testing(test_store)

    async def _gen():
        yield b"chunk1"
        yield b"chunk2"

    route_path = "/__test_traffic_streaming_probe"
    if not any(getattr(r, "path", None) == route_path for r in api.app.routes):
        @api.app.get(route_path)
        async def _streaming_probe():
            return StreamingResponse(_gen(), media_type="text/plain")

    try:
        client = TestClient(api.app, raise_server_exceptions=False)
        # Normal / health / unmatched 404 / streaming
        assert client.get("/health").status_code == 200
        assert client.get(route_path).status_code == 200
        assert client.get("/does-not-exist-xyz-123").status_code == 404

        # Maintenance 503 response
        fake_maint = MagicMock(message="Maintenance test", mode="full")
        with patch.object(api.config_service, "try_get_active_maintenance_nonblocking", return_value=(True, fake_maint)):
            assert client.get("/movies").status_code == 503

        # Fail-open: store crash must NOT break HTTP response
        with patch.object(test_store, "record_request", side_effect=RuntimeError("boom")):
            assert client.get("/health").status_code == 200

        test_store.flush_local()
        ov = test_store.get_overview(range_key="1h")
        # Streaming (200) + unmatched 404 (4xx) + maintenance /movies (503) = 3 product requests (/health excluded)
        assert ov["summary"]["totalRequests"] == 3
        assert ov["statusBreakdown"]["2xx"] == 1
        assert ov["statusBreakdown"]["4xx"] == 1
        assert ov["statusBreakdown"]["5xx"] == 1
        assert ov["summary"]["excludedInternalRequests"] == 1
    finally:
        set_traffic_store_for_testing(None)


# ---------------------------------------------------------------------------
# 14-15. Admin endpoint auth gate & bounded schema
# ---------------------------------------------------------------------------


def test_admin_traffic_endpoint_auth_and_schema(tmp_path):
    import api
    import traffic.routes as traffic_routes

    test_store = TrafficStore(
        db_path=str(tmp_path / "admin.db"),
        environment="production",
        enable_background_thread=False,
    )
    set_traffic_store_for_testing(test_store)
    try:
        client = TestClient(api.app)
        # Must reject unauthenticated callers
        unauth = client.get("/config/v1/admin/traffic/overview")
        assert unauth.status_code in (401, 403)

        # Authenticated admin receives full bounded schema
        api.app.dependency_overrides[traffic_routes.config_auth.require_admin_auth] = lambda: MagicMock()
        try:
            test_store.record_request(method="GET", path="/movies", status_code=200, latency_ms=25.0)
            test_store.flush_local()
            for rk in ("1h", "24h", "7d", "30d"):
                resp = client.get(f"/config/v1/admin/traffic/overview?range={rk}&environment=production")
                assert resp.status_code == 200
                body = resp.json()
                assert body["range"] == rk
                assert body["environment"] == "production"
                assert body["dataAvailable"] is True
                assert "summary" in body
                assert "statusBreakdown" in body
                assert "services" in body
                assert "excludedBreakdown" in body
                assert "trend" in body
                assert "coverageNote" in body
                assert "downloadsNote" in body
                assert body["summary"]["totalRequests"] == 1
        finally:
            api.app.dependency_overrides.pop(traffic_routes.config_auth.require_admin_auth, None)
    finally:
        set_traffic_store_for_testing(None)


def test_watch_party_share_route_classified_under_watch_party():
    res = classify_request("GET", "/share/v1/watch-party/abc123TOKEN456789")
    assert res.kind == "product"
    assert res.category_id == "watch_party"
    res_root = classify_request("GET", "/share/v1/watch-party")
    assert res_root.kind == "product"
    assert res_root.category_id == "watch_party"


def test_watch_party_sse_records_ttfb_not_full_stream_duration(tmp_path):
    import time as _time
    import api
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse

    test_store = TrafficStore(
        db_path=str(tmp_path / "sse.db"),
        environment="production",
        enable_background_thread=False,
    )
    set_traffic_store_for_testing(test_store)
    try:
        mini_app = FastAPI()
        mini_app.add_middleware(api._LaterboxRequestMiddleware)

        @mini_app.get("/watch-party/v1/rooms/{invite_token}/reactions/stream")
        async def _sse(invite_token: str):
            async def _gen():
                yield "event: ready\ndata: {}\n\n"
                await __import__("asyncio").sleep(0.18)
                yield "event: room_ended\ndata: {}\n\n"

            return StreamingResponse(_gen(), media_type="text/event-stream")

        client = TestClient(mini_app)
        t0 = _time.monotonic()
        resp = client.get("/watch-party/v1/rooms/token123456789012/reactions/stream")
        elapsed_ms = (_time.monotonic() - t0) * 1000.0
        assert resp.status_code == 200
        assert elapsed_ms >= 150.0

        test_store.flush_local()
        ov = test_store.get_overview(range_key="1h")
        wp = next(s for s in ov["services"] if s.get("serviceId") == "watch_party" or s.get("id") == "watch_party")
        assert wp["requests"] == 1
        assert wp["avgLatencyMs"] is not None
        # TTFB must be far below the 180ms stream lifetime.
        assert wp["avgLatencyMs"] < 120.0
    finally:
        set_traffic_store_for_testing(None)
