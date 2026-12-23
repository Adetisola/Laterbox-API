"""Regression tests for EI 2.0 sync pagination, idempotency, and Firestore durability."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest
from fastapi.testclient import TestClient

import api
import security
from ei.models import EiSignalEvent, SyncEntityEnvelope
from ei.repository import (
    EiPersistenceError,
    FirestoreEiRepository,
    InMemoryEiRepository,
    _safe_doc_id,
    set_ei_repository_for_testing,
)


class _FakeDocSnap:
    def __init__(self, doc_id: str, data: Optional[Dict[str, Any]], ref: "_FakeDocRef") -> None:
        self.id = doc_id
        self._data = copy.deepcopy(data) if data is not None else None
        self.exists = data is not None
        self.reference = ref

    def to_dict(self) -> Optional[Dict[str, Any]]:
        return copy.deepcopy(self._data) if self._data is not None else None


class _FakeDocRef:
    def __init__(self, db: "_FakeFirestoreDb", path: Tuple[str, ...]) -> None:
        self._db = db
        self._path = path
        self.id = path[-1]

    def collection(self, name: str) -> "_FakeCollectionRef":
        return _FakeCollectionRef(self._db, self._path + (name,))

    def get(self) -> _FakeDocSnap:
        self._db._maybe_fail("get", self._path)
        return _FakeDocSnap(self.id, self._db._docs.get(self._path), self)

    def set(self, data: Dict[str, Any], merge: bool = False) -> None:
        self._db._maybe_fail("set", self._path)
        self._db._set_path(self._path, data, merge=merge)

    def delete(self) -> None:
        self._db._maybe_fail("delete", self._path)
        self._db._docs.pop(self._path, None)


class _FakeQuery:
    def __init__(
        self,
        db: "_FakeFirestoreDb",
        path: Tuple[str, ...],
        filters: Optional[List[Tuple[str, str, Any]]] = None,
        order_field: Optional[str] = None,
        order_dir: str = "ASCENDING",
        limit_n: Optional[int] = None,
        start_after_id: Optional[str] = None,
    ) -> None:
        self._db = db
        self._path = path
        self._filters = list(filters or [])
        self._order_field = order_field
        self._order_dir = order_dir
        self._limit_n = limit_n
        self._start_after_id = start_after_id

    def where(self, field: str, op: str, value: Any) -> "_FakeQuery":
        return _FakeQuery(
            self._db,
            self._path,
            self._filters + [(field, op, value)],
            self._order_field,
            self._order_dir,
            self._limit_n,
            self._start_after_id,
        )

    def order_by(self, field: str, direction: str = "ASCENDING") -> "_FakeQuery":
        return _FakeQuery(
            self._db,
            self._path,
            self._filters,
            field,
            direction,
            self._limit_n,
            self._start_after_id,
        )

    def limit(self, n: int) -> "_FakeQuery":
        return _FakeQuery(
            self._db,
            self._path,
            self._filters,
            self._order_field,
            self._order_dir,
            n,
            self._start_after_id,
        )

    def start_after(self, snap: _FakeDocSnap) -> "_FakeQuery":
        return _FakeQuery(
            self._db,
            self._path,
            self._filters,
            self._order_field,
            self._order_dir,
            self._limit_n,
            snap.id,
        )

    def stream(self):
        self._db._maybe_fail("stream", self._path)
        prefix_len = len(self._path) + 1
        matched: List[Tuple[Tuple[str, ...], Dict[str, Any]]] = []
        for path, doc in self._db._docs.items():
            if len(path) != prefix_len or path[:-1] != self._path:
                continue
            ok = True
            for field, op, value in self._filters:
                val = doc.get(field)
                if op == "==":
                    ok = val == value
                elif op == ">":
                    ok = val is not None and val > value
                elif op == ">=":
                    ok = val is not None and val >= value
                else:
                    ok = False
                if not ok:
                    break
            if ok:
                matched.append((path, doc))

        if self._order_field:
            reverse = str(self._order_dir).upper().endswith("DESCENDING")
            matched.sort(
                key=lambda pair: (pair[1].get(self._order_field, 0), pair[0][-1]),
                reverse=reverse,
            )

        if self._start_after_id is not None:
            for idx, (path, _) in enumerate(matched):
                if path[-1] == self._start_after_id:
                    matched = matched[idx + 1 :]
                    break

        if self._limit_n is not None:
            matched = matched[: self._limit_n]

        return [_FakeDocSnap(path[-1], doc, _FakeDocRef(self._db, path)) for path, doc in matched]


class _FakeCollectionRef(_FakeQuery):
    def __init__(self, db: "_FakeFirestoreDb", path: Tuple[str, ...]) -> None:
        super().__init__(db, path)

    def document(self, doc_id: str) -> _FakeDocRef:
        return _FakeDocRef(self._db, self._path + (doc_id,))


class _FakeBatch:
    def __init__(self, db: "_FakeFirestoreDb") -> None:
        self._db = db
        self._ops: List[Tuple[str, Tuple[str, ...], Optional[Dict[str, Any]], bool]] = []

    def set(self, ref: _FakeDocRef, data: Dict[str, Any], merge: bool = False) -> None:
        self._ops.append(("set", ref._path, copy.deepcopy(data), merge))

    def delete(self, ref: _FakeDocRef) -> None:
        self._ops.append(("delete", ref._path, None, False))

    def commit(self) -> None:
        self._db._maybe_fail("batch_commit", ())
        self._db.batch_commit_sizes.append(len(self._ops))
        for kind, path, data, merge in self._ops:
            if kind == "set" and data is not None:
                self._db._set_path(path, data, merge=merge)
            elif kind == "delete":
                self._db._docs.pop(path, None)


class _FakeFirestoreDb:
    def __init__(self) -> None:
        self._docs: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        self.fail_on_op: Optional[str] = None
        self.get_all_calls: List[int] = []
        self.batch_commit_sizes: List[int] = []

    def _maybe_fail(self, op: str, path: Tuple[str, ...]) -> None:
        if self.fail_on_op == op or self.fail_on_op == "*":
            raise RuntimeError(f"Injected Firestore failure on {op}: {path}")

    def _set_path(self, path: Tuple[str, ...], data: Dict[str, Any], merge: bool = False) -> None:
        if merge and path in self._docs:
            merged = copy.deepcopy(self._docs[path])
            merged.update(copy.deepcopy(data))
            self._docs[path] = merged
        else:
            self._docs[path] = copy.deepcopy(data)

    def collection(self, name: str) -> _FakeCollectionRef:
        return _FakeCollectionRef(self, (name,))

    def get_all(self, refs: List[_FakeDocRef]) -> List[_FakeDocSnap]:
        self._maybe_fail("get_all", ())
        self.get_all_calls.append(len(refs))
        return [_FakeDocSnap(ref.id, self._docs.get(ref._path), ref) for ref in refs]

    def batch(self) -> _FakeBatch:
        return _FakeBatch(self)


def _setup_api_env(monkeypatch, repo) -> TestClient:
    monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
    monkeypatch.delenv("MOVIEBOX_REQUIRE_APPCHECK", raising=False)
    monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
    monkeypatch.delenv("FIREBASE_PROJECT_NUMBER", raising=False)
    monkeypatch.delenv("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", raising=False)
    monkeypatch.delenv("K_SERVICE", raising=False)
    set_ei_repository_for_testing(repo)
    return TestClient(api.app)


def _sync_envelope(entity_type: str, entity_id: str, updated_at_ms: int, deleted: bool = False) -> SyncEntityEnvelope:
    return SyncEntityEnvelope(
        entityType=entity_type,
        entityId=entity_id,
        updatedAtMs=updated_at_ms,
        deleted=deleted,
        payload={} if deleted else {"title": f"Title {entity_id}", "updatedAt": updated_at_ms},
    )


def test_safe_doc_id_collision_resistance_for_long_ids() -> None:
    assert _safe_doc_id("user:abc_123") == "user:abc_123"
    prefix = "saved_link:" + ("a" * 190)
    id_a = prefix + "_item_alpha"
    id_b = prefix + "_item_beta"
    doc_a = _safe_doc_id(id_a)
    doc_b = _safe_doc_id(id_b)
    assert doc_a != doc_b
    assert len(doc_a) <= 150
    assert len(doc_b) <= 150


def test_inmemory_pull_sync_items_paginated_tie_safe_and_no_future_cursor() -> None:
    repo = InMemoryEiRepository()
    scope = "user:tie_test"
    # Create 7 items with identical timestamp strictly in the past relative to _utc_now_ms().
    past_ts = 1_700_000_000_000
    items = [_sync_envelope("saved_link", f"link_{i:02d}", past_ts) for i in range(7)]
    applied, _ = repo.upsert_sync_items(scope, items)
    assert applied == 7

    collected: List[str] = []
    cursor_token: Optional[str] = None
    since_ms = 0
    pages = 0
    while True:
        pages += 1
        page, server_cursor, has_more, next_token = repo.pull_sync_items_paginated(
            scope,
            since_ms=since_ms,
            limit=3,
            cursor_token=cursor_token,
        )
        assert server_cursor == past_ts
        collected.extend(i.entityId for i in page)
        if not has_more:
            assert next_token is None
            break
        assert next_token is not None
        cursor_token = next_token

    assert pages == 3
    assert collected == [f"link_{i:02d}" for i in range(7)]


def test_firestore_sync_batching_and_keyset_pull_over_650_items(monkeypatch) -> None:
    fake_db = _FakeFirestoreDb()
    repo = FirestoreEiRepository(collection_prefix="test", db_override=fake_db)
    client = _setup_api_env(monkeypatch, repo)
    monkeypatch.setattr(
        security,
        "resolve_ei_identity",
        lambda _req, require_account=False: SimpleNamespace(
            scope_key="user:acct_650",
            auth_kind="account",
            uid="acct_650",
        ),
    )

    # 650 items split into 350 @ ts=5000 (spanning page boundaries) and 300 @ ascending ts.
    batch_items = [
        _sync_envelope("movie_watchlist", f"same_{i:03d}", 5_000).model_dump(mode="json")
        for i in range(350)
    ] + [
        _sync_envelope("saved_link", f"later_{i:03d}", 6_000 + i).model_dump(mode="json")
        for i in range(300)
    ]

    for idx, chunk in enumerate((batch_items[:400], batch_items[400:])):
        res = client.post(
            "/ei/v2/sync/push",
            json={
                "deviceId": "pixel_test",
                "operationId": f"op-batch-{idx}",
                "items": chunk,
                "events": [],
            },
        )
        assert res.status_code == 200
        assert res.json()["appliedItems"] == len(chunk)

    assert len(fake_db.get_all_calls) >= 2
    assert all(commit_size <= 400 for commit_size in fake_db.batch_commit_sizes)

    pulled_keys: List[str] = []
    token: Optional[str] = None
    pages = 0
    while True:
        pages += 1
        params: Dict[str, Any] = {"sinceMs": 0, "limit": 120}
        if token:
            params["cursorToken"] = token
        res = client.get("/ei/v2/sync/pull", params=params)
        assert res.status_code == 200
        body = res.json()
        pulled_keys.extend(f"{item['entityType']}:{item['entityId']}" for item in body["items"])
        if not body["hasMore"]:
            assert body["nextCursorToken"] is None
            break
        assert body["nextCursorToken"]
        token = body["nextCursorToken"]

    assert pages == 6
    assert len(pulled_keys) == 650
    assert len(set(pulled_keys)) == 650


def test_sync_push_operation_id_idempotency_and_lww(monkeypatch) -> None:
    fake_db = _FakeFirestoreDb()
    repo = FirestoreEiRepository(collection_prefix="test", db_override=fake_db)
    client = _setup_api_env(monkeypatch, repo)
    monkeypatch.setattr(
        security,
        "resolve_ei_identity",
        lambda _req, require_account=False: SimpleNamespace(
            scope_key="user:acct_idemp",
            auth_kind="account",
            uid="acct_idemp",
        ),
    )

    first = client.post(
        "/ei/v2/sync/push",
        json={
            "deviceId": "dev-a",
            "operationId": "op-unique-1",
            "items": [_sync_envelope("collection", "Work", 10_000).model_dump(mode="json")],
        },
    )
    assert first.status_code == 200
    assert first.json()["appliedItems"] == 1

    # Another device writes a newer version (ts=20_000).
    newer = client.post(
        "/ei/v2/sync/push",
        json={
            "deviceId": "dev-b",
            "operationId": "op-unique-2",
            "items": [_sync_envelope("collection", "Work", 20_000).model_dump(mode="json")],
        },
    )
    assert newer.status_code == 200
    assert newer.json()["appliedItems"] == 1

    # Retrying op-unique-1 returns cached idempotent result without overwriting ts=20_000.
    retry = client.post(
        "/ei/v2/sync/push",
        json={
            "deviceId": "dev-a",
            "operationId": "op-unique-1",
            "items": [_sync_envelope("collection", "Work", 10_000).model_dump(mode="json")],
        },
    )
    assert retry.status_code == 200
    assert retry.json()["appliedItems"] == 1

    pulled, _, _, _ = repo.pull_sync_items_paginated("user:acct_idemp", since_ms=0, limit=50)
    assert len(pulled) == 1
    assert pulled[0].updatedAtMs == 20_000

    # Pushing stale timestamp under a new operationId also fails LWW check cleanly.
    stale = client.post(
        "/ei/v2/sync/push",
        json={
            "deviceId": "dev-a",
            "operationId": "op-unique-3",
            "items": [_sync_envelope("collection", "Work", 15_000).model_dump(mode="json")],
        },
    )
    assert stale.status_code == 200
    assert stale.json()["appliedItems"] == 0


def test_link_guest_to_account_and_delete_scope_data_beyond_500() -> None:
    fake_db = _FakeFirestoreDb()
    repo = FirestoreEiRepository(collection_prefix="test", db_override=fake_db)
    guest_scope = "guest:guest_550"
    acct_scope = "user:acct_550"

    guest_signals = [
        EiSignalEvent(
            eventId=f"sig_{i:04d}",
            signalType="DWELL_READ",
            surfaceScope="LIBRARY",
            entityId=f"doc_{i}",
            createdAtMs=1_000 + i,
        )
        for i in range(520)
    ]
    for idx in range(0, len(guest_signals), 200):
        repo.ingest_signals(guest_scope, guest_signals[idx : idx + 200])

    guest_items = [_sync_envelope("saved_link", f"g_{i:04d}", 2_000 + i) for i in range(550)]
    repo.upsert_sync_items(guest_scope, guest_items)

    stats = repo.link_guest_to_account(guest_scope, acct_scope)
    assert stats["movedSignals"] == 520
    assert stats["movedSyncItems"] == 550

    acct_pulled_count = 0
    token = None
    while True:
        page, _, has_more, token = repo.pull_sync_items_paginated(
            acct_scope,
            since_ms=0,
            limit=400,
            cursor_token=token,
        )
        acct_pulled_count += len(page)
        if not has_more:
            break
    assert acct_pulled_count == 550

    assert repo.delete_scope_data(guest_scope) is True
    guest_prefix = ("test_ei_profiles", _safe_doc_id(guest_scope))
    leftovers = [path for path in fake_db._docs if path[:2] == guest_prefix]
    assert leftovers == []


def test_firestore_configure_rest_transport_sets_host_and_bounded_timeout(monkeypatch) -> None:
    from google.cloud import firestore_v1
    from google.cloud.firestore_v1.services.firestore import client as gapic_client
    from google.cloud.firestore_v1.services.firestore.transports import rest as fs_rest

    captured: Dict[str, Any] = {}

    class _FakeSession:
        def request(self, method: str, url: str, **kwargs: Any) -> Dict[str, Any]:
            captured["request_timeout"] = kwargs.get("timeout")
            return {"method": method, "url": url}

    class _FakeRestTransport:
        def __init__(self, *, host: str, credentials: Any) -> None:
            captured["host"] = host
            captured["credentials"] = credentials
            self._session = _FakeSession()

    class _FakeGapicClient:
        def __init__(self, *, transport: Any, client_options: Any = None) -> None:
            captured["gapic_transport"] = transport
            captured["client_options"] = client_options

    monkeypatch.setenv("LATERBOX_FIRESTORE_TRANSPORT", "rest")
    monkeypatch.setattr(fs_rest, "FirestoreRestTransport", _FakeRestTransport)
    monkeypatch.setattr(gapic_client, "FirestoreClient", _FakeGapicClient)

    class _StubFirestoreClient(firestore_v1.Client):
        _target = "firestore.googleapis.com:443"

    fake_creds = SimpleNamespace(token="fake")
    fake_client = _StubFirestoreClient.__new__(_StubFirestoreClient)
    fake_client._credentials = fake_creds
    fake_client._client_options = SimpleNamespace(api_endpoint="firestore.googleapis.com")

    FirestoreEiRepository._configure_rest_transport(fake_client)

    assert captured["host"] == "firestore.googleapis.com:443"
    assert captured["credentials"] is fake_creds
    assert captured["gapic_transport"] is fake_client._transport
    fake_client._transport._session.request("GET", "https://example.invalid", timeout=60.0)
    assert captured["request_timeout"] == 10.0


def test_fail_closed_503_on_firestore_errors_and_required_persistent_storage(monkeypatch) -> None:
    from ei.v3_models import ConsentUpdateRequestV3
    from ei.v3_repository import EiV3Repository, reset_ei_v3_repository_for_testing

    fake_db = _FakeFirestoreDb()
    repo = FirestoreEiRepository(collection_prefix="test", db_override=fake_db)
    client = _setup_api_env(monkeypatch, repo)
    # Opt test scope into cloud personalization using a separate clean in-memory v3 repo
    # so consent lookup succeeds while v2 Firestore operations trigger fail-closed 503.
    v3_consent_repo = reset_ei_v3_repository_for_testing(EiV3Repository(db_override=_FakeFirestoreDb()))
    v3_consent_repo.set_consent("user:acct_fail", ConsentUpdateRequestV3(cloudPersonalizationConsent=True))
    monkeypatch.setattr(
        security,
        "resolve_ei_identity",
        lambda _req, require_account=False: SimpleNamespace(
            scope_key="user:acct_fail",
            auth_kind="account",
            uid="acct_fail",
        ),
    )

    fake_db.fail_on_op = "get_all"
    push_res = client.post(
        "/ei/v2/sync/push",
        json={
            "deviceId": "dev-1",
            "operationId": "op-fail",
            "items": [_sync_envelope("saved_link", "k1", 1000).model_dump(mode="json")],
        },
    )
    assert push_res.status_code == 503
    assert push_res.json()["detail"]["code"] == "ei_persistence_unavailable"

    fake_db.fail_on_op = "stream"
    pull_res = client.get("/ei/v2/sync/pull", params={"sinceMs": 0})
    assert pull_res.status_code == 503

    sig_res = client.post(
        "/ei/v2/signals/batch",
        json={
            "deviceId": "dev-1",
            "events": [
                {
                    "eventId": "ev-fail-1",
                    "signalType": "DWELL_READ",
                    "surfaceScope": "LIBRARY",
                    "entityId": "k1",
                    "createdAtMs": 1000,
                }
            ],
        },
    )
    # Ingest checks existing docs with get_all first; failing * triggers 503 cleanly.
    fake_db.fail_on_op = "*"
    sig_res = client.post(
        "/ei/v2/signals/batch",
        json={
            "deviceId": "dev-1",
            "events": [
                {
                    "eventId": "ev-fail-1",
                    "signalType": "DWELL_READ",
                    "surfaceScope": "LIBRARY",
                    "entityId": "k1",
                    "createdAtMs": 1000,
                }
            ],
        },
    )
    assert sig_res.status_code == 503
    del_res = client.delete("/ei/v2/account/data")
    assert del_res.status_code == 503

    # Verify real client cache resets on error and required persistent storage fails closed when unconfigured.
    strict_repo = FirestoreEiRepository(collection_prefix="test")
    strict_repo._client = fake_db
    fake_db.fail_on_op = "get"
    with pytest.raises(EiPersistenceError):
        strict_repo.get_profile("user:reset_check")
    assert strict_repo._client is None

    monkeypatch.setenv("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", "true")
    monkeypatch.setattr(strict_repo, "_get_client", lambda: None)
    set_ei_repository_for_testing(strict_repo)
    missing_fs_res = client.get("/ei/v2/sync/pull", params={"sinceMs": 0})
    assert missing_fs_res.status_code == 503

    stats = strict_repo.get_operational_stats()
    assert stats["storageBackend"] == "in_memory"
    assert stats["firestoreConfigured"] is False
    assert stats["persistentStorageRequired"] is True
    assert "lastPersistenceError" in stats


def test_vercel_production_requires_persistent_storage_and_media_profile_fails_closed(monkeypatch) -> None:
    monkeypatch.delenv("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", raising=False)
    monkeypatch.delenv("K_SERVICE", raising=False)
    monkeypatch.setenv("VERCEL_ENV", "production")

    fake_db = _FakeFirestoreDb()
    repo = FirestoreEiRepository(collection_prefix="test")
    repo._client = fake_db
    fake_db.fail_on_op = "get"
    with pytest.raises(EiPersistenceError):
        repo.get_media_profile("moviebox:10")

    repo._client = fake_db
    fake_db.fail_on_op = "get_all"
    with pytest.raises(EiPersistenceError):
        repo.get_media_profiles_batch(["moviebox:10"])

    monkeypatch.setattr(repo, "_get_client", lambda: None)
    stats = repo.get_operational_stats()
    assert stats["persistentStorageRequired"] is True


def test_sync_tombstone_propagation_prevents_resurrection_across_devices(monkeypatch) -> None:
    fake_db = _FakeFirestoreDb()
    repo = FirestoreEiRepository(collection_prefix="test", db_override=fake_db)
    client = _setup_api_env(monkeypatch, repo)
    monkeypatch.setattr(
        security,
        "resolve_ei_identity",
        lambda _req, require_account=False: SimpleNamespace(
            scope_key="user:acct_tombstone",
            auth_kind="account",
            uid="acct_tombstone",
        ),
    )

    # Device A pushes active saved link
    res1 = client.post(
        "/ei/v2/sync/push",
        json={
            "deviceId": "dev-a",
            "operationId": "op-create",
            "items": [_sync_envelope("saved_link", "link:42", 1000).model_dump(mode="json")],
        },
    )
    assert res1.status_code == 200

    # Device A pushes durable tombstone for same item with newer timestamp
    res2 = client.post(
        "/ei/v2/sync/push",
        json={
            "deviceId": "dev-a",
            "operationId": "op-delete",
            "items": [_sync_envelope("saved_link", "link:42", 2000, deleted=True).model_dump(mode="json")],
        },
    )
    assert res2.status_code == 200

    # Stale retry / older write from Device B cannot resurrect deleted item
    res3 = client.post(
        "/ei/v2/sync/push",
        json={
            "deviceId": "dev-b",
            "operationId": "op-stale",
            "items": [_sync_envelope("saved_link", "link:42", 1500, deleted=False).model_dump(mode="json")],
        },
    )
    assert res3.status_code == 200

    # Device B pulls and receives deleted tombstone
    pull = client.get("/ei/v2/sync/pull", params={"sinceMs": 0})
    assert pull.status_code == 200
    items = pull.json()["items"]
    link_entries = [it for it in items if it["entityType"] == "saved_link" and it["entityId"] == "link:42"]
    assert len(link_entries) == 1
    assert link_entries[0]["deleted"] is True
    assert link_entries[0]["updatedAtMs"] == 2000

