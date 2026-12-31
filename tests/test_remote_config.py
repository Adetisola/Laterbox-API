import copy
from fastapi.testclient import TestClient

import api
import security
from config import auth as config_auth
from config import service as config_service
from config.models import AdminPrincipal, default_config_payload
from config.repository import FirestoreConfigRepository, InMemoryConfigRepository
from config.validation import validate_config_payload
from tests.test_security import _generate_rsa_jwk, _mint_appcheck_token


def _setup_appcheck(monkeypatch):
    security.reset_jwks_cache()
    priv, jwk = _generate_rsa_jwk("kid-rc")
    monkeypatch.setattr(security, "_fetch_appcheck_jwks", lambda: {"keys": [jwk]})
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "936855916350")
    monkeypatch.setenv(
        "MOVIEBOX_APPCHECK_ALLOWED_APP_IDS",
        "1:936855916350:android:faef1568ffc100c3a4a66f",
    )
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "1")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "0")
    return _mint_appcheck_token(priv, kid="kid-rc")


def _reset_env(repo=None):
    config_auth.reset_auth_state()
    config_service.set_config_repository_for_testing(repo or InMemoryConfigRepository())


# ---------------------------------------------------------------------------
# Fake Firestore DB for testing FirestoreConfigRepository transactions
# ---------------------------------------------------------------------------


class _FakeSnap:
    def __init__(self, doc_id: str, data):
        self.id = doc_id
        self._data = copy.deepcopy(data) if data is not None else None
        self.exists = data is not None

    def to_dict(self):
        return copy.deepcopy(self._data)


class _FakeDocRef:
    def __init__(self, store: dict, col_name: str, doc_id: str):
        self._store = store
        self._col_name = col_name
        self._doc_id = doc_id

    def get(self, transaction=None):
        _ = transaction
        return _FakeSnap(self._doc_id, self._store.setdefault(self._col_name, {}).get(self._doc_id))

    def set(self, data):
        self._store.setdefault(self._col_name, {})[self._doc_id] = copy.deepcopy(data)


class _FakeQuery:
    def __init__(self, docs, field, direction, limit_n=None):
        self._docs = docs
        self._field = field
        self._desc = str(direction).upper().startswith("DESC")
        self._limit = limit_n

    def limit(self, n):
        return _FakeQuery(self._docs, self._field, "DESCENDING" if self._desc else "ASCENDING", n)

    def stream(self):
        items = sorted(self._docs.items(), key=lambda kv: kv[1].get(self._field, 0), reverse=self._desc)
        if self._limit:
            items = items[: self._limit]
        return [_FakeSnap(k, v) for k, v in items]


class _FakeCollection:
    def __init__(self, store: dict, name: str):
        self._store = store
        self._name = name

    def document(self, doc_id: str):
        return _FakeDocRef(self._store, self._name, doc_id)

    def order_by(self, field: str, direction: str = "ASCENDING"):
        return _FakeQuery(self._store.get(self._name, {}), field, direction)


class _FakeTransaction:
    def __init__(self, store: dict):
        self._store = store
        self._ops = []

    def set(self, doc_ref: _FakeDocRef, data: dict):
        self._ops.append((doc_ref, copy.deepcopy(data)))

    def commit(self):
        for ref, data in self._ops:
            ref.set(data)


class _FakeFirestoreDb:
    def __init__(self):
        self.store = {}

    def collection(self, name: str):
        return _FakeCollection(self.store, name)

    def transaction(self):
        return _FakeTransaction(self.store)


class _TransactionalFirestoreRepo(FirestoreConfigRepository):
    def _run_transaction(self, db, fn, *, operation: str = "transaction"):
        try:
            tx = db.transaction()
            result = fn(tx)
            tx.commit()
            return result
        except Exception as exc:
            from fastapi import HTTPException

            if isinstance(exc, HTTPException):
                raise
            raise self._translate_firestore_error(operation, exc) from exc


def test_validation_rejects_invalid_and_unsafe_configurations():
    base = default_config_payload().model_dump(mode="json")

    bad_feat = copy.deepcopy(base)
    bad_feat["features"]["arbitrary_unknown_flag"] = False
    model, errs = validate_config_payload(bad_feat)
    assert model is None and any(e["field"] == "features" for e in errs)

    bad_ui = copy.deepcopy(base)
    bad_ui["ui"]["components"].append({"id": "bad", "type": "custom_html_widget", "surface": "inbox"})
    model, errs = validate_config_payload(bad_ui)
    assert model is None and errs

    bad_xss = copy.deepcopy(base)
    bad_xss["maintenance"] = {"enabled": True, "mode": "partial", "title": "<script>alert(1)</script>", "message": "ok", "allowLocalOfflineAccess": True}
    model, errs = validate_config_payload(bad_xss)
    assert model is None and any("maintenance" in e["field"] for e in errs)

    bad_ver = copy.deepcopy(base)
    bad_ver["versionPolicy"] = {"minimumSupportedVersionCode": 70, "recommendedVersionCode": 65, "enforcementEnabled": True, "recommendedTag": "", "updateMessage": ""}
    model, errs = validate_config_payload(bad_ver)
    assert model is None and any("minimumSupportedVersionCode" in e["field"] for e in errs)

    bad_dest = copy.deepcopy(base)
    bad_dest["announcements"] = [{"id": "a1", "title": "Hi", "message": "Msg", "actionDestination": "javascript:alert(1)"}]
    model, errs = validate_config_payload(bad_dest)
    assert model is None and any("actionDestination" in e["field"] for e in errs)


def test_firestore_repository_transactions_revisions_and_rollback():
    db = _FakeFirestoreDb()
    repo = _TransactionalFirestoreRepo(db_client=db, prefix="laterbox")
    admin = AdminPrincipal(uid="admin-1", email="admin@example.com")

    pub0 = repo.get_published()
    assert pub0.revision == 0

    cfg1 = default_config_payload()
    cfg1.features["movies_recommendations_enabled"] = False
    repo.save_draft(cfg1, admin)
    pub1 = repo.publish_draft(expected_base_revision=0, summary="Disable recs", actor=admin)
    assert pub1.revision == 1
    assert pub1.config.features["movies_recommendations_enabled"] is False

    # Stale base revision must fail with 409 Conflict
    try:
        repo.publish_draft(expected_base_revision=0, summary="Stale", actor=admin)
        raise AssertionError("Expected 409 conflict")
    except Exception as exc:
        assert getattr(exc, "status_code", None) == 409

    cfg2 = default_config_payload()
    cfg2.maintenance.enabled = True
    cfg2.maintenance.mode = "partial"
    cfg2.maintenance.title = "Catalogue Maintenance"
    repo.save_draft(cfg2, admin)
    pub2 = repo.publish_draft(expected_base_revision=1, summary="Enable partial maintenance", actor=admin)
    assert pub2.revision == 2

    # Rollback to revision 1 creates immutable revision 3
    pub3 = repo.rollback_to_revision(
        target_revision=1,
        expected_current_revision=2,
        summary="Revert maintenance",
        actor=admin,
    )
    assert pub3.revision == 3
    assert pub3.rollbackFromRevision == 1
    assert pub3.config.maintenance.enabled is False
    assert pub3.config.features["movies_recommendations_enabled"] is False

    revisions = repo.list_revisions()
    assert [r.revision for r in revisions] == [3, 2, 1]
    audits = repo.list_audit_events()
    assert any(a.action == "rollback" and a.revision == 3 for a in audits)


def test_public_endpoint_requires_appcheck_and_supports_etag_and_capability_filtering(monkeypatch):
    _reset_env()
    appcheck = _setup_appcheck(monkeypatch)
    client = TestClient(api.app)

    # Missing App Check rejected
    assert client.get("/config/v1/published").status_code == 401

    resp = client.get(
        "/config/v1/published?versionCode=62&versionName=1.0.62&capabilities=feature:movies_tv_enabled,ui:hero_carousel",
        headers={"X-Firebase-AppCheck": appcheck},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["revision"] == 0
    assert list(body["features"].keys()) == ["movies_tv_enabled"]
    assert all(c["type"] == "hero_carousel" for c in body["ui"]["components"])
    etag = resp.headers["ETag"]

    # Conditional 304 Not Modified
    not_mod = client.get(
        "/config/v1/published?versionCode=62&versionName=1.0.62&capabilities=feature:movies_tv_enabled,ui:hero_carousel",
        headers={"X-Firebase-AppCheck": appcheck, "If-None-Match": etag},
    )
    assert not_mod.status_code == 304


def test_admin_endpoints_enforce_firebase_admin_claims_distinct_from_appcheck(monkeypatch):
    _reset_env()
    appcheck = _setup_appcheck(monkeypatch)
    client = TestClient(api.app)

    # App Check alone must NOT grant admin access
    assert client.get("/config/v1/admin/overview", headers={"X-Firebase-AppCheck": appcheck}).status_code == 401

    # Non-admin Firebase user gets 403 Forbidden
    monkeypatch.setattr(
        config_auth,
        "verify_firebase_admin_id_token",
        lambda tok: config_auth._principal_from_claims({"uid": "user-1", "email": "user@example.com"}),
    )
    assert client.get("/config/v1/admin/overview", headers={"Authorization": "Bearer user-tok"}).status_code == 403

    # Revoked / invalid token gets 401
    def _raise_revoked(_tok):
        from fastapi import HTTPException
        raise HTTPException(status_code=401, detail="Revoked")

    monkeypatch.setattr(config_auth, "verify_firebase_admin_id_token", _raise_revoked)
    assert client.get("/config/v1/admin/overview", headers={"Authorization": "Bearer revoked-tok"}).status_code == 401

    # Valid admin session cookie succeeds
    monkeypatch.setattr(
        config_auth,
        "verify_firebase_admin_session_cookie",
        lambda c: AdminPrincipal(uid="admin-1", email="admin@example.com", claims={"admin": True}),
    )
    ok = client.get("/config/v1/admin/overview", headers={"X-Firebase-Session": "valid-cookie"})
    assert ok.status_code == 200
    assert ok.json()["publishedRevision"] == 0


def test_admin_draft_validate_publish_rollback_and_cache_invalidation(monkeypatch):
    _reset_env()
    appcheck = _setup_appcheck(monkeypatch)
    monkeypatch.setattr(
        config_auth,
        "verify_firebase_admin_session_cookie",
        lambda c: AdminPrincipal(uid="admin-9", email="ops@example.com", claims={"admin": True}),
    )
    headers = {"X-Firebase-Session": "admin-cookie"}
    client = TestClient(api.app)

    # Prime public cache
    p0 = client.get("/config/v1/published", headers={"X-Firebase-AppCheck": appcheck})
    assert p0.status_code == 200 and p0.json()["revision"] == 0

    candidate = default_config_payload().model_dump(mode="json")
    candidate["features"]["ai_assistant_enabled"] = False
    candidate["versionPolicy"]["recommendedVersionCode"] = 63
    candidate["versionPolicy"]["recommendedTag"] = "v1.0.63"

    val = client.post("/config/v1/admin/draft/validate", json={"config": candidate}, headers=headers)
    assert val.status_code == 200
    assert val.json()["valid"] is True
    assert any("ai_assistant_enabled" in d for d in val.json()["diff"])

    saved = client.put("/config/v1/admin/draft", json={"config": candidate}, headers=headers)
    assert saved.status_code == 200

    pub = client.post(
        "/config/v1/admin/publish",
        json={"expectedBaseRevision": 0, "summary": "Disable AI temporarily", "confirm": True},
        headers=headers,
    )
    assert pub.status_code == 200
    assert pub.json()["revision"] == 1

    # Public endpoint immediately reflects new revision (cache invalidated on publish)
    p1 = client.get("/config/v1/published", headers={"X-Firebase-AppCheck": appcheck})
    assert p1.status_code == 200
    assert p1.json()["revision"] == 1
    assert p1.json()["features"]["ai_assistant_enabled"] is False

    # Audit log is read-only and recorded events
    audit = client.get("/config/v1/admin/audit", headers=headers)
    assert audit.status_code == 200
    assert len(audit.json()["events"]) >= 2
    assert client.delete("/config/v1/admin/audit", headers=headers).status_code == 405


def test_firestore_outage_serves_stale_cache_when_warm_and_503_when_cold(monkeypatch):
    _reset_env()
    try:
        appcheck = _setup_appcheck(monkeypatch)
        client = TestClient(api.app)

        # Warm cache
        assert client.get("/config/v1/published", headers={"X-Firebase-AppCheck": appcheck}).status_code == 200

        class _FailingRepo(InMemoryConfigRepository):
            def get_published(self):
                raise RuntimeError("Firestore unavailable")

        # Swap repo without clearing cache via internal override + force TTL expiry
        with config_service._state_lock:
            config_service._repo_override = _FailingRepo()
            config_service._published_cache["fetched_at"] -= 3600.0

        stale_resp = client.get("/config/v1/published", headers={"X-Firebase-AppCheck": appcheck})
        assert stale_resp.status_code == 200
        assert stale_resp.headers.get("X-Laterbox-Config-Cache") == "stale"

        # Cold failure returns 503
        config_service.reset_config_cache()
        cold_resp = client.get("/config/v1/published", headers={"X-Firebase-AppCheck": appcheck})
        assert cold_resp.status_code == 503
    finally:
        config_service.set_config_repository_for_testing(None)


def test_admin_direct_atomic_publish_and_concurrent_conflict_protection(monkeypatch):
    _reset_env()
    appcheck = _setup_appcheck(monkeypatch)
    current_admin = {"uid": "admin-a", "email": "alice@laterbox.app"}
    monkeypatch.setattr(
        config_auth,
        "verify_firebase_admin_session_cookie",
        lambda c: AdminPrincipal(
            uid=current_admin["uid"],
            email=current_admin["email"],
            claims={"admin": True},
        ),
    )
    headers = {"X-Firebase-Session": "admin-cookie"}
    client = TestClient(api.app)

    # Admin A and Admin B both start from published revision 0
    pub_initial = client.get("/config/v1/admin/published", headers=headers).json()
    assert pub_initial["revision"] == 0

    cfg_a = default_config_payload().model_dump(mode="json")
    cfg_a["features"]["ai_assistant_enabled"] = False

    cfg_b = default_config_payload().model_dump(mode="json")
    cfg_b["maintenance"]["enabled"] = True
    cfg_b["maintenance"]["mode"] = "partial"
    cfg_b["maintenance"]["title"] = "Maintenance"
    cfg_b["maintenance"]["message"] = "Online search paused."

    # Admin A publishes directly without calling PUT /draft
    resp_a = client.post(
        "/config/v1/admin/publish",
        json={
            "expectedBaseRevision": 0,
            "summary": "Pause Assistant temporarily",
            "confirm": True,
            "config": cfg_a,
        },
        headers=headers,
    )
    assert resp_a.status_code == 200
    assert resp_a.json()["revision"] == 1
    assert resp_a.json()["config"]["features"]["ai_assistant_enabled"] is False

    # Admin B attempts to publish stale base revision 0 -> must fail atomically with 409 Conflict
    current_admin["uid"] = "admin-b"
    current_admin["email"] = "bob@laterbox.app"
    resp_b_stale = client.post(
        "/config/v1/admin/publish",
        json={
            "expectedBaseRevision": 0,
            "summary": "Enable partial maintenance",
            "confirm": True,
            "config": cfg_b,
        },
        headers=headers,
    )
    assert resp_b_stale.status_code == 409
    assert resp_b_stale.json()["detail"]["code"] == "revision_conflict"
    assert resp_b_stale.json()["detail"]["currentRevision"] == 1

    # Admin A's published config remains intact
    live = client.get("/config/v1/published", headers={"X-Firebase-AppCheck": appcheck}).json()
    assert live["revision"] == 1
    assert live["features"]["ai_assistant_enabled"] is False
    assert live["maintenance"]["enabled"] is False


def _make_minimal_png_bytes(width: int = 640, height: int = 360) -> bytes:
    import struct
    import zlib

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    idat = zlib.compress(b"\x00\x00\x00\x00")
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def test_checkpoint3_schema_multi_surface_hero_carousel_and_featured_limit():
    cfg = default_config_payload()
    assert [c.type for c in cfg.ui.components] == ["hero_carousel"]

    raw = cfg.model_dump(mode="json")
    raw["maintenance"] = {
        "enabled": True,
        "mode": "partial",
        "title": "",
        "message": "Online services paused.",
        "allowLocalOfflineAccess": True,
        "showBannerInNormalMode": False,
    }
    raw["announcements"] = [
        {
            "id": "notice_col",
            "title": "",
            "message": "Collections sync tip",
            "severity": "info",
            "surface": "collections",
            "surfaces": ["collections", "downloads"],
            "enabled": True,
        },
        {
            "id": "notice_inbox_movies",
            "title": "",
            "message": "Watchlist updated",
            "severity": "warning",
            "surface": "inbox",
            "surfaces": ["inbox", "assistant"],
            "enabled": True,
        },
    ]
    raw["ui"]["components"] = [
        {
            "id": "movies_hero_default",
            "type": "hero_carousel",
            "surface": "movies",
            "visible": True,
            "order": 10,
            "autoAdvanceMs": 7000,
            "slides": [
                {
                    "id": "slide_1",
                    "imageUrl": "/config/v1/assets/hero_1234567890abcdef",
                    "heading": "Weekend Spotlight",
                    "subtitle": "Hand-picked dramas",
                    "actionLabel": "Browse",
                    "actionDestination": "movies",
                    "enabled": True,
                    "order": 1,
                }
            ],
        },
        {
            "id": "feat_1",
            "type": "featured_callout_card",
            "surface": "movies",
            "visible": True,
            "order": 20,
            "title": "Curated Picks",
            "subtitle": "Watch now",
            "actionLabel": "Open",
            "actionDestination": "collections",
        },
    ]
    validated, errs = validate_config_payload(raw)
    assert validated is not None, errs

    # Rejects > 1 active featured_callout_card
    too_many = copy.deepcopy(raw)
    too_many["ui"]["components"].append(
        {
            "id": "feat_2",
            "type": "featured_callout_card",
            "surface": "movies",
            "visible": True,
            "order": 30,
            "title": "Second Card",
            "actionLabel": "Open",
            "actionDestination": "movies",
        }
    )
    bad_model, bad_errs = validate_config_payload(too_many)
    assert bad_model is None and any("Featured Card" in e["message"] for e in bad_errs)

    from config.validation import filter_config_for_client

    # Legacy client (v1.0.65) only receives legacy surfaces and omits collections-only notice
    legacy = filter_config_for_client(
        validated,
        client_version_code=198,
        client_capabilities={"feature:movies_tv_enabled", "ui:hero_carousel", "ui:featured_callout_card"},
    )
    assert [a["id"] for a in legacy["announcements"]] == ["notice_inbox_movies"]
    assert legacy["announcements"][0]["surfaces"] == ["inbox"]

    # Modern client receives all targeted surfaces
    modern = filter_config_for_client(
        validated,
        client_version_code=199,
        client_capabilities={"multi_surface", "ui:hero_carousel", "ui:featured_callout_card"},
    )
    assert [a["id"] for a in modern["announcements"]] == ["notice_col", "notice_inbox_movies"]
    assert modern["announcements"][0]["surfaces"] == ["collections", "downloads"]
    hero_modern = next(c for c in modern["ui"]["components"] if c["type"] == "hero_carousel")
    assert hero_modern["visible"] is True
    assert hero_modern["autoAdvanceMs"] == 7000
    assert [s["id"] for s in hero_modern["slides"]] == ["slide_1"]

    # Empty custom slides preserves hero_carousel component so Android default trending carousel renders
    empty_slides_raw = copy.deepcopy(raw)
    empty_slides_raw["ui"]["components"][0]["slides"] = []
    empty_validated, empty_errs = validate_config_payload(empty_slides_raw)
    assert empty_validated is not None, empty_errs
    empty_modern = filter_config_for_client(
        empty_validated,
        client_version_code=199,
        client_capabilities={"multi_surface", "ui:hero_carousel"},
    )
    hero_empty = next(c for c in empty_modern["ui"]["components"] if c["type"] == "hero_carousel")
    assert hero_empty["visible"] is True
    assert hero_empty["slides"] == []


def test_hero_asset_upload_validation_and_serving(monkeypatch):
    _reset_env()
    monkeypatch.setattr(
        config_auth,
        "verify_firebase_admin_session_cookie",
        lambda c: AdminPrincipal(uid="admin-1", email="ops@laterbox.app", claims={"admin": True}),
    )
    client = TestClient(api.app)
    headers = {"X-Firebase-Session": "admin-cookie"}

    # Unauthenticated upload blocked
    assert client.post("/config/v1/admin/hero-assets", content=b"123").status_code == 401

    # Invalid file bytes rejected with 422
    bad_magic = client.post(
        "/config/v1/admin/hero-assets",
        content=b"<svg><script>alert(1)</script></svg>",
        headers={**headers, "Content-Type": "image/png", "X-Asset-Filename": "evil.png"},
    )
    assert bad_magic.status_code == 422

    # Undersized dimensions rejected
    tiny_png = _make_minimal_png_bytes(width=120, height=80)
    bad_dims = client.post(
        "/config/v1/admin/hero-assets",
        content=tiny_png,
        headers={**headers, "Content-Type": "image/png", "X-Asset-Filename": "tiny.png"},
    )
    assert bad_dims.status_code == 422

    # Valid PNG accepted and served with nosniff
    valid_png = _make_minimal_png_bytes(width=1280, height=720)
    ok_resp = client.post(
        "/config/v1/admin/hero-assets",
        content=valid_png,
        headers={**headers, "Content-Type": "image/png", "X-Asset-Filename": "banner.png"},
    )
    assert ok_resp.status_code == 200
    meta = ok_resp.json()
    assert meta["width"] == 1280 and meta["height"] == 720
    assert meta["url"].startswith("/config/v1/assets/hero_")

    served = client.get(meta["url"])
    assert served.status_code == 200
    assert served.headers["content-type"] == "image/png"
    assert served.headers["x-content-type-options"] == "nosniff"
    assert served.content == valid_png


def test_maintenance_mode_gates_online_endpoints_while_preserving_config_and_health(monkeypatch):
    _reset_env()
    try:
        appcheck = _setup_appcheck(monkeypatch)
        monkeypatch.setattr(
            config_auth,
            "verify_firebase_admin_session_cookie",
            lambda c: AdminPrincipal(uid="admin-1", email="ops@laterbox.app", claims={"admin": True}),
        )
        client = TestClient(api.app)

        cfg = default_config_payload().model_dump(mode="json")
        cfg["maintenance"] = {
            "enabled": True,
            "mode": "partial",
            "title": "",
            "message": "Online services paused while upgrading catalogues.",
            "allowLocalOfflineAccess": True,
            "showBannerInNormalMode": False,
        }
        pub = client.post(
            "/config/v1/admin/publish",
            json={"expectedBaseRevision": 0, "summary": "Enable maintenance", "confirm": True, "config": cfg},
            headers={"X-Firebase-Session": "admin-cookie"},
        )
        assert pub.status_code == 200

        # Online routes return 503 with structured maintenance response
        search_resp = client.get("/search?q=inception", headers={"X-Firebase-AppCheck": appcheck})
        assert search_resp.status_code == 503
        assert search_resp.json()["maintenanceMode"] == "partial"

        title_resp = client.post(
            "/ai/v1/titles/generate",
            json={"firstUserMessage": "Hello"},
            headers={"X-Firebase-AppCheck": appcheck},
        )
        assert title_resp.status_code == 503

        # Exempt routes stay live
        assert client.get("/health").status_code == 200
        assert client.get("/config/v1/published", headers={"X-Firebase-AppCheck": appcheck}).status_code == 200
    finally:
        config_service.set_config_repository_for_testing(None)


def test_published_config_headers_default_interval_and_five_second_ttl(monkeypatch):
    _reset_env()
    try:
        monkeypatch.delenv("LATERBOX_CONFIG_CACHE_TTL_SEC", raising=False)
        appcheck = _setup_appcheck(monkeypatch)
        client = TestClient(api.app)

        # Default payload advertises 15s minRefreshIntervalSeconds for responsive propagation
        resp = client.get("/config/v1/published", headers={"X-Firebase-AppCheck": appcheck})
        assert resp.status_code == 200
        assert resp.headers.get("Cache-Control") == "private, no-cache"
        assert resp.json()["general"]["minRefreshIntervalSeconds"] == 15
        etag = resp.headers["ETag"]

        # 304 Not Modified also uses private, no-cache
        not_mod = client.get(
            "/config/v1/published",
            headers={"X-Firebase-AppCheck": appcheck, "If-None-Match": etag},
        )
        assert not_mod.status_code == 304
        assert not_mod.headers.get("Cache-Control") == "private, no-cache"
        assert not_mod.headers.get("ETag") == etag

        # Default TTL is 300s: stays hit within <300s, becomes miss once >=300s elapsed
        with config_service._state_lock:
            config_service._published_cache["fetched_at"] -= 120.0
        _, status_within_300s = config_service.get_published_cached()
        assert status_within_300s == "hit"

        with config_service._state_lock:
            config_service._published_cache["fetched_at"] -= 185.0
        _, status_after_300s = config_service.get_published_cached()
        assert status_after_300s == "miss"
    finally:
        config_service.set_config_repository_for_testing(None)


def test_notice_inclusive_version_boundaries_67_to_68_all_six_surfaces_and_maintenance(monkeypatch):
    _reset_env()
    try:
        appcheck = _setup_appcheck(monkeypatch)
        monkeypatch.setattr(
            config_auth,
            "verify_firebase_admin_session_cookie",
            lambda c: AdminPrincipal(uid="admin-1", email="ops@laterbox.app", claims={"admin": True}),
        )
        client = TestClient(api.app)
        admin_headers = {"X-Firebase-Session": "admin-cookie"}
        all_surfaces = ["inbox", "collections", "movies", "downloads", "archive", "assistant"]
        caps = ",".join(["multi_surface", "ui:floating_notice"] + [f"surface:{s}" for s in all_surfaces])

        # 1. Publish notice with maxVersionCode = 67 on all 6 surfaces
        cfg = default_config_payload().model_dump(mode="json")
        cfg["announcements"] = [
            {
                "id": "notice-1",
                "title": "Update Tip",
                "message": "Please check the latest build.",
                "severity": "info",
                "surface": "inbox",
                "surfaces": all_surfaces,
                "dismissible": True,
                "actionLabel": "Release Notes",
                "actionDestination": "https://laterbox.app/changelog",
                "minVersionCode": 0,
                "maxVersionCode": 67,
                "enabled": True,
            }
        ]
        pub1 = client.post(
            "/config/v1/admin/publish",
            json={"expectedBaseRevision": 0, "summary": "Max 67", "confirm": True, "config": cfg},
            headers=admin_headers,
        )
        assert pub1.status_code == 200
        assert pub1.json()["config"]["announcements"][0]["maxVersionCode"] == 67

        r67 = client.get(f"/config/v1/published?versionCode=67&capabilities={caps}", headers={"X-Firebase-AppCheck": appcheck})
        r68_before = client.get(f"/config/v1/published?versionCode=68&capabilities={caps}", headers={"X-Firebase-AppCheck": appcheck})
        r69 = client.get(f"/config/v1/published?versionCode=69&capabilities={caps}", headers={"X-Firebase-AppCheck": appcheck})
        assert [a["id"] for a in r67.json()["announcements"]] == ["notice-1"]
        assert r67.json()["announcements"][0]["surfaces"] == all_surfaces
        assert r68_before.json()["announcements"] == []
        assert r69.json()["announcements"] == []
        etag_68_before = r68_before.headers["ETag"]

        # 2. Update maxVersionCode from 67 -> 68 and publish: build 68 MUST immediately receive it and ETag MUST change
        cfg["announcements"][0]["maxVersionCode"] = 68
        pub2 = client.post(
            "/config/v1/admin/publish",
            json={"expectedBaseRevision": 1, "summary": "Raise max to 68", "confirm": True, "config": cfg},
            headers=admin_headers,
        )
        assert pub2.status_code == 200
        assert pub2.json()["config"]["announcements"][0]["maxVersionCode"] == 68

        r68_after = client.get(
            f"/config/v1/published?versionCode=68&capabilities={caps}",
            headers={"X-Firebase-AppCheck": appcheck, "If-None-Match": etag_68_before},
        )
        assert r68_after.status_code == 200
        assert r68_after.headers["ETag"] != etag_68_before
        assert [a["id"] for a in r68_after.json()["announcements"]] == ["notice-1"]
        assert r68_after.json()["announcements"][0]["maxVersionCode"] == 68
        assert r68_after.json()["announcements"][0]["surfaces"] == all_surfaces

        r69_after = client.get(f"/config/v1/published?versionCode=69&capabilities={caps}", headers={"X-Firebase-AppCheck": appcheck})
        assert r69_after.json()["announcements"] == []

        # 3. Lower maxVersionCode back to 67: build 68 is excluded again
        cfg["announcements"][0]["maxVersionCode"] = 67
        pub3 = client.post(
            "/config/v1/admin/publish",
            json={"expectedBaseRevision": 2, "summary": "Lower max to 67", "confirm": True, "config": cfg},
            headers=admin_headers,
        )
        assert pub3.status_code == 200
        r68_lowered = client.get(
            f"/config/v1/published?versionCode=68&capabilities={caps}",
            headers={"X-Firebase-AppCheck": appcheck, "If-None-Match": r68_after.headers["ETag"]},
        )
        assert r68_lowered.status_code == 200
        assert r68_lowered.json()["announcements"] == []

        # 4. Paused notice is excluded; duplicate notice IDs are rejected
        cfg["announcements"][0]["enabled"] = False
        pub4 = client.post(
            "/config/v1/admin/publish",
            json={"expectedBaseRevision": 3, "summary": "Pause notice", "confirm": True, "config": cfg},
            headers=admin_headers,
        )
        assert pub4.status_code == 200
        assert client.get(f"/config/v1/published?versionCode=67&capabilities={caps}", headers={"X-Firebase-AppCheck": appcheck}).json()["announcements"] == []

        dup_cfg = copy.deepcopy(cfg)
        dup_cfg["announcements"].append(copy.deepcopy(dup_cfg["announcements"][0]))
        _, dup_errs = validate_config_payload(dup_cfg)
        assert any("Duplicate announcement id" in e["message"] for e in dup_errs)
    finally:
        config_service.set_config_repository_for_testing(None)


def test_publish_app_version_enforcement_63_to_72_and_immediate_readback(monkeypatch):
    db = _FakeFirestoreDb()
    repo = _TransactionalFirestoreRepo(db_client=db, prefix="laterbox")
    _reset_env(repo)
    try:
        appcheck = _setup_appcheck(monkeypatch)
        monkeypatch.setattr(
            config_auth,
            "verify_firebase_admin_session_cookie",
            lambda c: AdminPrincipal(uid="admin-1", email="ops@laterbox.app", claims={"admin": True}),
        )
        client = TestClient(api.app)
        admin_headers = {"X-Firebase-Session": "admin-cookie"}

        # 1. Publish blocking policy for CI release codes 194 (v1.0.63) -> 206 (v1.0.72) alongside notices & maintenance
        cfg = default_config_payload().model_dump(mode="json")
        cfg["versionPolicy"] = {
            "minimumSupportedVersionCode": 194,
            "recommendedVersionCode": 206,
            "enforcementEnabled": True,
            "enforcementMode": "enforce",
            "minimumSupportedTag": "v1.0.63",
            "recommendedTag": "v1.0.72",
            "updateMessage": "Please update to v1.0.72 to continue using online services.",
        }
        cfg["maintenance"] = {
            "enabled": False,
            "mode": "none",
            "title": "Planned maintenance",
            "message": "Routine maintenance tonight.",
            "allowLocalOfflineAccess": True,
            "showBannerInNormalMode": True,
        }
        cfg["announcements"] = [
            {
                "id": "enforcement-notice",
                "title": "Update Recommended",
                "message": "Builds 63 to 71 see this tip.",
                "severity": "warning",
                "surface": "inbox",
                "surfaces": ["inbox", "movies"],
                "dismissible": False,
                "actionLabel": "Update",
                "actionDestination": "",
                "minVersionCode": 63,
                "maxVersionCode": 71,
                "enabled": True,
            }
        ]

        val_resp = client.post("/config/v1/admin/draft/validate", json={"config": cfg}, headers=admin_headers)
        assert val_resp.status_code == 200
        assert val_resp.json()["valid"] is True

        pub_resp = client.post(
            "/config/v1/admin/publish",
            json={
                "expectedBaseRevision": 0,
                "summary": "Enforce min v1.0.63 (194), recommend v1.0.72 (206)",
                "confirm": True,
                "config": cfg,
            },
            headers=admin_headers,
        )
        assert pub_resp.status_code == 200
        pub_json = pub_resp.json()
        assert pub_json["revision"] == 1
        assert pub_json["config"]["versionPolicy"]["minimumSupportedVersionCode"] == 194
        assert pub_json["config"]["versionPolicy"]["recommendedVersionCode"] == 206
        assert pub_json["config"]["versionPolicy"]["enforcementEnabled"] is True
        assert pub_json["config"]["versionPolicy"]["enforcementMode"] == "enforce"

        # 2. Also verify sequential publish using raw build numbers 63 -> 72
        cfg_raw = copy.deepcopy(cfg)
        cfg_raw["versionPolicy"]["minimumSupportedVersionCode"] = 63
        cfg_raw["versionPolicy"]["recommendedVersionCode"] = 72
        pub2 = client.post(
            "/config/v1/admin/publish",
            json={
                "expectedBaseRevision": 1,
                "summary": "Enforce build 63 -> 72",
                "confirm": True,
                "config": cfg_raw,
            },
            headers=admin_headers,
        )
        assert pub2.status_code == 200
        assert pub2.json()["revision"] == 2

        # Immediate read-back from both admin and public published endpoints
        admin_pub = client.get("/config/v1/admin/published", headers=admin_headers)
        assert admin_pub.status_code == 200
        assert admin_pub.json()["revision"] == 2
        assert admin_pub.json()["config"]["versionPolicy"]["minimumSupportedVersionCode"] == 63
        assert admin_pub.json()["config"]["versionPolicy"]["recommendedVersionCode"] == 72

        public_pub = client.get(
            "/config/v1/published?versionCode=63&refresh=true",
            headers={"X-Firebase-AppCheck": appcheck},
        )
        assert public_pub.status_code == 200
        assert public_pub.json()["revision"] == 2
        assert public_pub.json()["versionPolicy"]["enforcementMode"] == "enforce"
        assert public_pub.json()["versionPolicy"]["enforcementEnabled"] is True
        assert [a["id"] for a in public_pub.json()["announcements"]] == ["enforcement-notice"]
    finally:
        config_service.set_config_repository_for_testing(None)


def test_publish_firestore_failures_return_structured_errors_without_partial_writes(monkeypatch):
    from google.api_core import exceptions as api_core_exceptions

    db = _FakeFirestoreDb()
    repo = _TransactionalFirestoreRepo(db_client=db, prefix="laterbox")
    _reset_env(repo)
    try:
        monkeypatch.setattr(
            config_auth,
            "verify_firebase_admin_session_cookie",
            lambda c: AdminPrincipal(uid="admin-1", email="ops@laterbox.app", claims={"admin": True}),
        )
        client = TestClient(api.app)
        admin_headers = {"X-Firebase-Session": "admin-cookie"}

        # Seed initial valid published revision 1
        seed_cfg = default_config_payload().model_dump(mode="json")
        seed_res = client.post(
            "/config/v1/admin/publish",
            json={"expectedBaseRevision": 0, "summary": "Seed rev 1", "confirm": True, "config": seed_cfg},
            headers=admin_headers,
        )
        assert seed_res.status_code == 200
        snapshot_before = copy.deepcopy(db.store)

        failing_cfg = copy.deepcopy(seed_cfg)
        failing_cfg["versionPolicy"] = {
            "minimumSupportedVersionCode": 63,
            "recommendedVersionCode": 72,
            "enforcementEnabled": True,
            "enforcementMode": "enforce",
            "minimumSupportedTag": "v1.0.63",
            "recommendedTag": "v1.0.72",
            "updateMessage": "Blocking update.",
        }

        class _FailingTx(_FakeTransaction):
            def __init__(self, store, exc_factory):
                super().__init__(store)
                self._exc_factory = exc_factory

            def commit(self):
                raise self._exc_factory()

        cases = [
            (lambda: api_core_exceptions.DeadlineExceeded("504 Deadline Exceeded"), 504, "firestore_timeout"),
            (lambda: api_core_exceptions.ServiceUnavailable("503 Service Unavailable"), 503, "firestore_unavailable"),
            (lambda: ValueError("Transaction failed after max_attempts."), 409, "transaction_conflict"),
        ]
        for exc_factory, expected_status, expected_code in cases:
            repo._cached_db = db
            repo._cached_db_id = ""
            monkeypatch.setattr(db, "transaction", lambda f=exc_factory: _FailingTx(db.store, f))
            resp = client.post(
                "/config/v1/admin/publish",
                json={"expectedBaseRevision": 1, "summary": "Should fail safely", "confirm": True, "config": failing_cfg},
                headers=admin_headers,
            )
            assert resp.status_code == expected_status
            assert resp.headers["content-type"].startswith("application/json")
            body = resp.json()
            assert body["detail"]["code"] == expected_code
            # Verify atomic rollback / zero partial writes across published, revisions, draft, and audit
            assert db.store == snapshot_before
            if expected_status in (503, 504):
                assert repo._cached_db is None
    finally:
        config_service.set_config_repository_for_testing(None)


def test_admin_publish_rejects_invalid_payload_and_unauthenticated_requests(monkeypatch):
    _reset_env()
    try:
        client = TestClient(api.app)

        # Unauthenticated request must fail with 401/403, never 500
        unauth = client.post(
            "/config/v1/admin/publish",
            json={"expectedBaseRevision": 0, "summary": "Unauth", "confirm": True, "config": default_config_payload().model_dump(mode="json")},
        )
        assert unauth.status_code in (401, 403)

        monkeypatch.setattr(
            config_auth,
            "verify_firebase_admin_session_cookie",
            lambda c: AdminPrincipal(uid="admin-1", email="ops@laterbox.app", claims={"admin": True}),
        )
        bad_cfg = default_config_payload().model_dump(mode="json")
        bad_cfg["versionPolicy"] = {
            "minimumSupportedVersionCode": 75,
            "recommendedVersionCode": 72,
            "enforcementEnabled": True,
            "enforcementMode": "enforce",
            "minimumSupportedTag": "v1.0.75",
            "recommendedTag": "v1.0.72",
            "updateMessage": "",
        }
        bad_resp = client.post(
            "/config/v1/admin/publish",
            json={"expectedBaseRevision": 0, "summary": "Invalid range", "confirm": True, "config": bad_cfg},
            headers={"X-Firebase-Session": "admin-cookie"},
        )
        assert bad_resp.status_code == 422
    finally:
        config_service.set_config_repository_for_testing(None)


def test_analytics_overview_firestore_failure_returns_structured_503(monkeypatch):
    from analytics import repository as analytics_repository

    class _FailingAnalyticsRepo:
        def get_overview(self, **kwargs):
            _ = kwargs
            raise RuntimeError("simulated firestore timeout")

    _reset_env()
    analytics_repository.set_analytics_repository_for_testing(_FailingAnalyticsRepo())
    try:
        monkeypatch.setattr(
            config_auth,
            "verify_firebase_admin_session_cookie",
            lambda c: AdminPrincipal(uid="admin-1", email="ops@laterbox.app", claims={"admin": True}),
        )
        client = TestClient(api.app)
        resp = client.get("/config/v1/admin/analytics/overview", headers={"X-Firebase-Session": "admin-cookie"})
        assert resp.status_code == 503
        body = resp.json()
        assert body["detail"]["code"] == "analytics_unavailable"
    finally:
        analytics_repository.set_analytics_repository_for_testing(None)
        config_service.set_config_repository_for_testing(None)


def test_admin_publish_partial_maintenance_and_rest_transport_bounded_timeout(monkeypatch):
    import requests as req_lib
    from google.auth.credentials import AnonymousCredentials
    from google.cloud import firestore_v1

    db = _FakeFirestoreDb()
    repo = _TransactionalFirestoreRepo(db_client=db, prefix="laterbox")
    _reset_env(repo)
    try:
        monkeypatch.setattr(
            config_auth,
            "verify_firebase_admin_session_cookie",
            lambda c: AdminPrincipal(uid="admin-1", email="ops@laterbox.app", claims={"admin": True}),
        )
        client = TestClient(api.app)
        admin_headers = {"X-Firebase-Session": "admin-cookie"}

        cfg = default_config_payload().model_dump(mode="json")
        cfg["maintenance"] = {
            "enabled": True,
            "mode": "partial",
            "title": "Maintenance",
            "message": "Online streaming is paused temporarily.",
            "allowLocalOfflineAccess": True,
            "showBannerInNormalMode": True,
        }
        pub_resp = client.post(
            "/config/v1/admin/publish",
            json={
                "expectedBaseRevision": 0,
                "summary": "Service status -> Partial Maintenance",
                "confirm": True,
                "config": cfg,
            },
            headers=admin_headers,
        )
        assert pub_resp.status_code == 200
        pub_body = pub_resp.json()
        assert pub_body["revision"] == 1
        assert pub_body["config"]["maintenance"]["enabled"] is True
        assert pub_body["config"]["maintenance"]["mode"] == "partial"

        # Verify FirestoreRestTransport attaches onto live firestore_v1.Client and bounds timeout
        fs_client = firestore_v1.Client(project="laterbox-test", credentials=AnonymousCredentials())
        configured = FirestoreConfigRepository._configure_rest_transport(fs_client)
        assert type(configured._firestore_api._transport).__name__ == "FirestoreRestTransport"
        translated = repo._translate_firestore_error("publish_draft", req_lib.exceptions.ReadTimeout("slow"))
        assert translated.status_code == 504
        assert translated.detail["code"] == "firestore_timeout"

        from google.api_core import exceptions as api_core_exceptions
        quota_err = repo._translate_firestore_error(
            "publish_draft", api_core_exceptions.TooManyRequests("429 Quota exceeded.")
        )
        assert quota_err.status_code == 503
        assert quota_err.detail["code"] == "firestore_quota_exceeded"
        assert "daily write quota" in quota_err.detail["message"].lower()

        read_quota_err = repo._translate_firestore_error(
            "get_published", api_core_exceptions.ResourceExhausted("429 Quota exceeded.")
        )
        assert read_quota_err.status_code == 503
        assert read_quota_err.detail["code"] == "firestore_quota_exceeded"
        assert "daily read quota" in read_quota_err.detail["message"].lower()

        rate_err = repo._translate_firestore_error(
            "publish_draft", api_core_exceptions.TooManyRequests("Too much contention on these documents.")
        )
        assert rate_err.status_code == 503
        assert rate_err.detail["code"] == "firestore_rate_limited"
    finally:
        config_service.set_config_repository_for_testing(None)


def test_notice_duration_timers_and_notices_endpoint_filter_expired(monkeypatch) -> None:
    from datetime import datetime, timedelta, timezone
    from config import validation as cfg_validation

    repo = InMemoryConfigRepository()
    _reset_env(repo)
    try:
        appcheck = _setup_appcheck(monkeypatch)
        monkeypatch.setattr(
            config_auth,
            "verify_firebase_admin_session_cookie",
            lambda c: AdminPrincipal(uid="admin-1", email="ops@laterbox.app", claims={"admin": True}),
        )
        admin_headers = {"X-Firebase-Session": "admin-cookie"}
        client = TestClient(api.app)

        base_now = datetime(2026, 11, 26, 12, 0, 0, tzinfo=timezone.utc)

        cfg = default_config_payload().model_dump(mode="json")
        cfg["maintenance"] = {
            "enabled": True,
            "mode": "partial",
            "title": "Timed Strip",
            "message": "Strip active for 1 hour",
            "allowLocalOfflineAccess": True,
            "showBannerInNormalMode": True,
            "duration_hours": 1,
        }
        cfg["announcements"] = [
            {
                "id": "timed_screen_notice",
                "title": "1h Notice",
                "message": "Expires after 1 hour",
                "severity": "info",
                "surface": "inbox",
                "surfaces": ["inbox", "movies"],
                "dismissible": True,
                "actionLabel": "",
                "actionDestination": "",
                "minVersionCode": 0,
                "maxVersionCode": 0,
                "enabled": True,
                "duration_hours": 1,
            },
            {
                "id": "endless_screen_notice",
                "title": "Ongoing",
                "message": "No expiry notice",
                "severity": "info",
                "surface": "inbox",
                "surfaces": ["inbox"],
                "dismissible": True,
                "actionLabel": "",
                "actionDestination": "",
                "minVersionCode": 0,
                "maxVersionCode": 0,
                "enabled": True,
                "duration_hours": 0,
            },
        ]

        pub_resp = client.post(
            "/config/v1/admin/publish",
            json={
                "expectedBaseRevision": 0,
                "summary": "Add 1h timed notices",
                "confirm": True,
                "config": cfg,
            },
            headers=admin_headers,
        )
        assert pub_resp.status_code == 200
        pub_cfg = pub_resp.json()["config"]
        assert pub_cfg["maintenance"]["expires_at"] is not None
        assert pub_cfg["announcements"][0]["expires_at"] is not None
        assert pub_cfg["announcements"][1]["expires_at"] is None

        # Active right now via /notices and /config/v1/notices
        n_active = client.get("/notices?refresh=true", headers={"X-Firebase-AppCheck": appcheck})
        assert n_active.status_code == 200
        n_data = n_active.json()
        assert n_data["topStrip"]["enabled"] is True
        assert {item["id"] for item in n_data["screenNotices"]} == {
            "timed_screen_notice",
            "endless_screen_notice",
        }

        # Verify mocked clock 61 minutes past starts_at filters out expired top strip + 1h screen notice
        validated_model, errs = cfg_validation.validate_config_payload(
            {
                **cfg,
                "maintenance": {**cfg["maintenance"], "starts_at": base_now.isoformat().replace("+00:00", "Z")},
                "announcements": [
                    {**cfg["announcements"][0], "starts_at": base_now.isoformat().replace("+00:00", "Z")},
                    cfg["announcements"][1],
                ],
            }
        )
        assert not errs and validated_model is not None
        filtered_at_30m = cfg_validation.filter_config_for_client(
            validated_model,
            now=base_now + timedelta(minutes=30),
        )
        assert filtered_at_30m["maintenance"]["enabled"] is True
        assert len(filtered_at_30m["announcements"]) == 2

        filtered_at_61m = cfg_validation.filter_config_for_client(
            validated_model,
            now=base_now + timedelta(minutes=61),
        )
        assert filtered_at_61m["maintenance"]["enabled"] is False
        assert filtered_at_61m["maintenance"]["mode"] == "none"
        assert [a["id"] for a in filtered_at_61m["announcements"]] == ["endless_screen_notice"]

        # Verify /config/v1/notices with expired notice stored in repo returns filtered payload
        validated_model.maintenance.expires_at = (datetime.now(timezone.utc) - timedelta(minutes=2)).isoformat().replace("+00:00", "Z")
        validated_model.announcements[0].expires_at = validated_model.maintenance.expires_at
        repo.publish_draft(
            expected_base_revision=1,
            summary="Expired notice test",
            actor=AdminPrincipal(uid="admin-1", email="admin@laterbox.app"),
            config=validated_model,
        )
        config_service.reset_config_cache()
        n_after = client.get("/config/v1/notices?refresh=true", headers={"X-Firebase-AppCheck": appcheck})
        assert n_after.status_code == 200
        assert n_after.json()["topStrip"]["enabled"] is False
        assert [item["id"] for item in n_after.json()["screenNotices"]] == ["endless_screen_notice"]
        assert ("GET", "/notices") in security.GUEST_ALLOWED_ROUTES
        assert ("GET", "/config/v1/notices") in security.GUEST_ALLOWED_ROUTES
    finally:
        config_service.set_config_repository_for_testing(None)


def test_experience_intelligence_kill_switches_validation_and_filtering(monkeypatch):
    _reset_env()
    appcheck = _setup_appcheck(monkeypatch)
    db = _FakeFirestoreDb()
    repo = _TransactionalFirestoreRepo(db_client=db, prefix="laterbox")
    config_service.set_config_repository_for_testing(repo)
    config_service.reset_config_cache()
    try:
        cfg = default_config_payload()
        assert cfg.features["experience_intelligence_enabled"] is True
        assert cfg.features["contextual_notification_governor_enabled"] is True
        cfg.features["experience_intelligence_enabled"] = False
        cfg.features["contextual_notification_governor_enabled"] = False

        validated, errs = validate_config_payload(cfg.model_dump(mode="json"))
        assert not errs and validated is not None
        repo.publish_draft(
            expected_base_revision=0,
            summary="Test Experience Intelligence kill switches",
            actor=AdminPrincipal(uid="admin-1", email="admin@laterbox.app"),
            config=validated,
        )
        config_service.reset_config_cache()

        client = TestClient(api.app)
        resp_old = client.get(
            "/config/v1/published?versionCode=83&capabilities=feature:experience_intelligence_enabled,feature:contextual_notification_governor_enabled",
            headers={"X-Firebase-AppCheck": appcheck},
        )
        assert resp_old.status_code == 200
        assert resp_old.json()["features"] == {}

        resp_new = client.get(
            "/config/v1/published?versionCode=84&capabilities=feature:experience_intelligence_enabled,feature:contextual_notification_governor_enabled",
            headers={"X-Firebase-AppCheck": appcheck},
        )
        assert resp_new.status_code == 200
        assert resp_new.json()["features"] == {
            "experience_intelligence_enabled": False,
            "contextual_notification_governor_enabled": False,
        }
    finally:
        config_service.set_config_repository_for_testing(None)


def test_normal_mode_top_strip_banner_respects_schedule_window():
    from datetime import datetime, timedelta, timezone
    from config import models as cfg_models, validation as cfg_validation

    base_now = datetime(2026, 11, 27, 12, 0, 0, tzinfo=timezone.utc)
    cfg = cfg_models.default_config_payload().model_dump(mode="json")
    cfg["maintenance"] = {
        **cfg["maintenance"],
        "enabled": False,
        "mode": "none",
        "showBannerInNormalMode": True,
        "title": "Normal Strip",
        "message": "Scheduled top banner in normal mode",
        "starts_at": (base_now + timedelta(minutes=10)).isoformat().replace("+00:00", "Z"),
        "duration_hours": 1.0,
    }
    validated, errs = cfg_validation.validate_config_payload(cfg)
    assert not errs and validated is not None

    before_start = cfg_validation.filter_config_for_client(validated, now=base_now)
    assert before_start["maintenance"]["showBannerInNormalMode"] is False

    during_window = cfg_validation.filter_config_for_client(
        validated, now=base_now + timedelta(minutes=30)
    )
    assert during_window["maintenance"]["showBannerInNormalMode"] is True
    assert during_window["maintenance"]["enabled"] is False

    after_end = cfg_validation.filter_config_for_client(
        validated, now=base_now + timedelta(minutes=75)
    )
    assert after_end["maintenance"]["showBannerInNormalMode"] is False










def test_maintenance_banner_tone_contract_defaults_validation_and_publish():
    from config.models import default_config_payload
    from config.validation import compute_config_diff, validate_config_payload

    # 1. Older payload without bannerTone defaults to 'success' without changing mode/enabled
    legacy = default_config_payload().model_dump(mode="json")
    legacy["maintenance"].pop("bannerTone", None)
    legacy["maintenance"]["showBannerInNormalMode"] = True
    legacy["maintenance"]["message"] = "Everything running smoothly."
    parsed_legacy, errs = validate_config_payload(legacy)
    assert errs == []
    assert parsed_legacy is not None
    assert parsed_legacy.maintenance.bannerTone == "success"
    assert parsed_legacy.maintenance.enabled is False
    assert parsed_legacy.maintenance.mode == "none"

    # 2. All four valid tones accepted while staying in normal operation (enabled=False, mode='none')
    for tone in ("success", "info", "warning", "critical"):
        payload = default_config_payload().model_dump(mode="json")
        payload["maintenance"]["showBannerInNormalMode"] = True
        payload["maintenance"]["message"] = f"Notice for {tone}"
        payload["maintenance"]["bannerTone"] = tone
        parsed, val_errs = validate_config_payload(payload)
        assert val_errs == []
        assert parsed is not None
        assert parsed.maintenance.bannerTone == tone
        assert parsed.maintenance.enabled is False
        assert parsed.maintenance.mode == "none"

    # 3. Invalid tone is rejected
    bad = default_config_payload().model_dump(mode="json")
    bad["maintenance"]["bannerTone"] = "purple"
    parsed_bad, bad_errs = validate_config_payload(bad)
    assert parsed_bad is None
    assert len(bad_errs) > 0

    # 4. Diff summary surfaces bannerTone changes explicitly
    cfg_a = default_config_payload()
    cfg_b = default_config_payload()
    cfg_b.maintenance.showBannerInNormalMode = True
    cfg_b.maintenance.message = "Scheduled CDN check tonight."
    cfg_b.maintenance.bannerTone = "warning"
    diff = compute_config_diff(cfg_a, cfg_b)
    assert any("bannerTone success->warning" in line for line in diff)


def test_festive_experience_defaults_and_backward_compatibility():
    from config.models import default_config_payload
    from config.validation import validate_config_payload

    # Older payload without festiveExperience must validate cleanly and default to disabled
    legacy = default_config_payload().model_dump(mode="json")
    legacy.pop("festiveExperience", None)
    parsed, errs = validate_config_payload(legacy)
    assert errs == []
    assert parsed is not None
    fe = parsed.festiveExperience
    assert fe.enabled is False
    assert fe.christmas.enabled is False
    assert fe.newYear.enabled is False
    assert fe.winterAtmosphere.snowIntensity == 35
    assert fe.winterAtmosphere.startMonthDay == "12-18"
    assert fe.winterAtmosphere.endMonthDay == "01-01"
    assert fe.newYear.countdown.leadDays == 7
    assert fe.newYear.countdown.headerRotationIntervalSeconds == 8
    assert fe.newYear.celebration.headlineLine1 == "HAPPY"
    assert fe.newYear.celebration.headlineLine2 == "NEW YEAR"


def test_festive_experience_validation_bounds_and_schedules():
    from config.models import default_config_payload
    from config.validation import validate_config_payload

    # Invalid snow intensity
    bad_snow = default_config_payload().model_dump(mode="json")
    bad_snow["festiveExperience"]["winterAtmosphere"]["snowIntensity"] = 101
    parsed, errs = validate_config_payload(bad_snow)
    assert parsed is None and errs

    # Invalid fireworks intensity
    bad_fw = default_config_payload().model_dump(mode="json")
    bad_fw["festiveExperience"]["newYear"]["celebration"]["fireworksIntensity"] = -5
    parsed, errs = validate_config_payload(bad_fw)
    assert parsed is None and errs

    # Invalid calendar MM-DD dates (02-30, 13-01, bad format)
    for bad_date in ("02-30", "13-01", "12/25", "2026-12-25"):
        bad_sched = default_config_payload().model_dump(mode="json")
        bad_sched["festiveExperience"]["winterAtmosphere"]["startMonthDay"] = bad_date
        parsed, errs = validate_config_payload(bad_sched)
        assert parsed is None and any("startMonthDay" in e["field"] for e in errs), f"Expected error for {bad_date}"

    # Invalid countdown leadDays and rotation interval
    bad_lead = default_config_payload().model_dump(mode="json")
    bad_lead["festiveExperience"]["newYear"]["countdown"]["leadDays"] = 0
    parsed, errs = validate_config_payload(bad_lead)
    assert parsed is None and errs

    bad_rot = default_config_payload().model_dump(mode="json")
    bad_rot["festiveExperience"]["newYear"]["countdown"]["headerRotationIntervalSeconds"] = 2
    parsed, errs = validate_config_payload(bad_rot)
    assert parsed is None and errs

    # Unsafe HTML/script markup rejected
    bad_html = default_config_payload().model_dump(mode="json")
    bad_html["festiveExperience"]["christmas"]["modal"]["message"] = "<script>alert(1)</script>"
    parsed, errs = validate_config_payload(bad_html)
    assert parsed is None and any("christmas.modal.message" in e["field"] for e in errs)

    # Message length boundary rejected
    bad_len = default_config_payload().model_dump(mode="json")
    bad_len["festiveExperience"]["christmas"]["modal"]["message"] = "A" * 401
    parsed, errs = validate_config_payload(bad_len)
    assert parsed is None and errs

    # Unknown campaign/property rejected (extra="forbid")
    bad_extra = default_config_payload().model_dump(mode="json")
    bad_extra["festiveExperience"]["valentines"] = {"enabled": True}
    parsed, errs = validate_config_payload(bad_extra)
    assert parsed is None and errs


def test_festive_experience_publish_readback_diff_and_rollback():
    from config.models import AdminPrincipal, default_config_payload
    from config.repository import InMemoryConfigRepository
    from config import service as config_service
    from config.validation import compute_config_diff

    repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(repo)
    try:
        admin = AdminPrincipal(uid="admin-1", email="admin@laterbox.xyz")
        initial = repo.get_published()
        # Publish baseline revision 1 (festive disabled) so revision history has a rollback target
        baseline_cfg = default_config_payload().model_dump(mode="json")
        baseline = config_service.publish_draft(
            expected_base_revision=initial.revision,
            summary="Baseline revision before festive test",
            actor=admin,
            raw_config=baseline_cfg,
        )

        candidate = default_config_payload().model_dump(mode="json")
        candidate["festiveExperience"]["enabled"] = True
        candidate["festiveExperience"]["winterAtmosphere"]["snowIntensity"] = 60
        candidate["festiveExperience"]["christmas"]["enabled"] = True
        candidate["festiveExperience"]["christmas"]["modal"]["headline"] = "Joyful Christmas"
        candidate["festiveExperience"]["newYear"]["enabled"] = True
        candidate["festiveExperience"]["newYear"]["celebration"]["fireworksIntensity"] = 70

        # Validate & diff
        val = config_service.validate_draft_payload(candidate)
        assert val["valid"] is True
        assert any("festiveExperience.enabled: False->True" in d for d in val["diff"])
        assert any("snow=True(60%)" in d for d in val["diff"])
        assert any("festiveExperience.christmas:" in d for d in val["diff"])
        assert any("festiveExperience.newYear:" in d for d in val["diff"])

        # Publish
        published = config_service.publish_draft(
            expected_base_revision=baseline.revision,
            summary="Enable festive staging test",
            actor=admin,
            raw_config=candidate,
        )
        assert published.revision == baseline.revision + 1
        assert published.config.festiveExperience.enabled is True
        assert published.config.festiveExperience.winterAtmosphere.snowIntensity == 60

        # Readback via client published payload
        client_body, _etag, _cache = config_service.build_client_published_payload(force_refresh=True)
        assert client_body["festiveExperience"]["enabled"] is True
        assert client_body["festiveExperience"]["winterAtmosphere"]["snowIntensity"] == 60
        assert client_body["festiveExperience"]["christmas"]["modal"]["headline"] == "Joyful Christmas"
        assert client_body["festiveExperience"]["newYear"]["celebration"]["fireworksIntensity"] == 70

        # Capabilities catalog advertises festiveExperience
        caps = config_service.get_capabilities_catalog()
        assert caps["festiveExperience"]["supported"] is True
        assert "christmas" in caps["festiveExperience"]["campaigns"]
        assert "newYear" in caps["festiveExperience"]["campaigns"]

        # Rollback restores default-disabled festive config
        rolled = config_service.rollback_revision(
            target_revision=baseline.revision,
            expected_current_revision=published.revision,
            summary="Rollback festive staging test",
            actor=admin,
        )
        assert rolled.config.festiveExperience.enabled is False
        diff_back = compute_config_diff(published.config, rolled.config)
        assert any("festiveExperience.enabled: True->False" in d for d in diff_back)
    finally:
        config_service.set_config_repository_for_testing(None)


def test_auto_recommendation_updates_payload_and_etag_without_republishing(monkeypatch):
    import updates

    _reset_env()
    config = default_config_payload().model_dump(mode="json")
    config["versionPolicy"].update(
        enforcementMode="monitor", minimumSupportedVersionCode=199,
        recommendLatestRelease=True, recommendedVersionCode=200,
        recommendedTag="v1.0", updateMessage="Manual message",
    )
    published = config_service.publish_draft(
        expected_base_revision=0, summary="Follow latest stable release",
        actor=AdminPrincipal(uid="admin-1"), raw_config=config,
    )
    latest = [(201, "v1.1")]
    monkeypatch.setattr(updates, "get_latest_production_recommendation", lambda: latest[0])
    first, first_etag, _ = config_service.build_client_published_payload(client_version_code=200)
    assert first["versionPolicy"]["recommendedVersionCode"] == 201
    assert first["versionPolicy"]["updateMessage"] == ""
    latest[0] = (202, "v1.2")
    second, second_etag, _ = config_service.build_client_published_payload(client_version_code=200)
    assert second_etag != first_etag
    assert second["revision"] == published.revision
    assert second["versionPolicy"]["recommendedTag"] == "v1.2"
    assert second["versionPolicy"]["minimumSupportedVersionCode"] == 199
    assert published.config.versionPolicy.updateMessage == "Manual message"

    latest[0] = None
    unavailable, _, _ = config_service.build_client_published_payload(client_version_code=200)
    assert unavailable["versionPolicy"]["recommendedVersionCode"] == 0


def test_latest_production_recommendation_requires_stable_release_with_apk(monkeypatch):
    import updates

    release = {
        "tag_name": "v1.2", "draft": False, "prerelease": False,
        "assets": [{"name": "Laterbox-Universal.apk", "id": 123}],
    }

    def get_latest(repo):
        assert repo == "Adetisola/Laterbox"
        return release, "miss"

    monkeypatch.delenv("LATERBOX_GITHUB_REPO", raising=False)
    monkeypatch.setattr(updates, "_get_latest_release_cached", get_latest)
    monkeypatch.setattr(updates, "_resolve_release_version_code", lambda repo, rel: 202)
    try:
        for overrides, expected in (
            ({}, (202, "v1.2")),
            ({"prerelease": True}, None),
            ({"prerelease": False, "draft": True}, None),
            ({"draft": False, "assets": []}, None),
        ):
            updates.reset_update_caches()
            release.update(overrides)
            assert updates.get_latest_production_recommendation() == expected
    finally:
        updates.reset_update_caches()
