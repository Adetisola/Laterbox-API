"""Opt-in factories and test doubles shared by API tests."""

from __future__ import annotations

import copy
import json
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ei.v3_models import CatalogRecordV3
from ei.v3_repository import EiV3Repository, _shard_id_for_media_key
from storage.sqlite_firestore import SqliteFirestoreClient


def make_sqlite_client(
    db_path: str | Path | None = None,
    *,
    tmp_path: Path | None = None,
    filename: str = "firestore.db",
) -> SqliteFirestoreClient:
    """Open in-memory SQLite by default, or use a file for multi-client tests."""
    if db_path is not None and tmp_path is not None:
        raise ValueError("Provide either db_path or tmp_path")
    if tmp_path is not None:
        db_path = tmp_path / filename
    return SqliteFirestoreClient(":memory:" if db_path is None else str(db_path))


def make_ei_v3_repository(
    prefix: str | None = None, *, db: Any = None
) -> EiV3Repository:
    """Create an independent repository, optionally sharing a supplied database."""
    return EiV3Repository(prefix=prefix, db_override=db)


def make_catalog_record(
    canonical_id: str = "",
    *,
    media_key: str | None = None,
    title: str = "Test title",
    **fields: Any,
) -> CatalogRecordV3:
    """Use the canonical ID as the media key by default, with model field overrides."""
    if media_key is None:
        media_key = canonical_id or "moviebox:test"
    return CatalogRecordV3(
        canonicalId=canonical_id,
        mediaKey=media_key,
        title=title,
        **fields,
    )


def make_test_client(app: FastAPI | None = None, **options: Any) -> TestClient:
    """Use the API app by default and forward TestClient options when supplied."""
    if app is None:
        from api import app as api_app

        app = api_app
    return TestClient(app, **options)


def request_headers(
    *,
    api_key: str | None = None,
    app_check: str | None = None,
    firebase_auth: str | None = None,
    admin_key: str | None = None,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build explicit credentials, including the diagnostics admin bearer key."""
    headers = {
        "X-API-Key": api_key,
        "X-Firebase-AppCheck": app_check,
        "X-Firebase-Auth": firebase_auth,
        "Authorization": None if admin_key is None else f"Bearer {admin_key}",
    }
    result = {name: value for name, value in headers.items() if value is not None}
    result.update(extra or {})
    return result


def generate_rsa_jwk(
    kid: str = "test-kid-1",
) -> tuple[rsa.RSAPrivateKey, dict[str, Any]]:
    """Generate an ephemeral App Check signing key and its public JWK."""
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key()))
    public_jwk.update(kid=kid, use="sig", alg="RS256")
    return private_key, public_jwk


def mint_appcheck_token(
    private_key: rsa.RSAPrivateKey,
    kid: str = "test-kid-1",
    project_number: str = "936855916350",
    app_id: str = "1:936855916350:android:faef1568ffc100c3a4a66f",
    exp_offset: int = 3600,
    aud: str | list[str] | None = None,
    iss: str | None = None,
) -> str:
    """Sign an App Check test token with optional claim overrides."""
    now = int(time.time())
    if aud is None:
        aud = [f"projects/{project_number}", "projects/laterbox-test"]
    if iss is None:
        iss = f"https://firebaseappcheck.googleapis.com/{project_number}"
    payload = {
        "sub": app_id,
        "aud": aud,
        "iss": iss,
        "iat": now,
        "exp": now + exp_offset,
    }
    return jwt.encode(payload, private_key, algorithm="RS256", headers={"kid": kid})


class FirestoreSnapshot:
    """A snapshot that returns a shallow copy of its document data."""

    def __init__(
        self,
        doc_id: str,
        data: dict[str, Any] | None = None,
        *,
        reference: Any = None,
        deep_copy: bool = False,
    ) -> None:
        self.id = doc_id
        self._deep_copy = deep_copy
        self._data = (copy.deepcopy(data) if deep_copy else dict(data)) if data is not None else None
        self.exists = data is not None
        self.reference = reference

    def to_dict(self) -> dict[str, Any] | None:
        if self._data is None:
            return None
        return copy.deepcopy(self._data) if self._deep_copy else dict(self._data)


def apply_firestore_merge(target: dict[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]:
    """Mirror Firestore set(merge=True) with nested maps and Increment/Maximum sentinels."""
    for key, val in payload.items():
        sentinel = type(val).__name__
        if sentinel == "Increment" and hasattr(val, "value"):
            target[key] = int(target.get(key, 0) or 0) + int(val.value)
        elif sentinel == "Maximum" and hasattr(val, "value"):
            target[key] = max(target.get(key, 0) or 0, val.value)
        elif isinstance(val, dict):
            existing = target.get(key)
            if not isinstance(existing, dict):
                existing = {}
                target[key] = existing
            apply_firestore_merge(existing, val)
        else:
            target[key] = copy.deepcopy(val)
    return target


class FirestoreDocRef:
    """In-memory document reference supporting subcollections, counters, and transactions."""

    def __init__(self, db: InMemoryFirestoreDb, path: tuple[str, ...]) -> None:
        self._db = db
        self._path = path
        self.id = path[-1]

    @property
    def col_name(self) -> str:
        return self._path[-2] if len(self._path) >= 2 else ""

    def collection(self, name: str) -> FirestoreCollectionRef:
        return self._db._collection_for_path(self._path + (name,))

    def get(self, transaction: Any = None, timeout: Any = None) -> FirestoreSnapshot:
        _ = timeout
        if transaction is not None and hasattr(transaction, "get_doc"):
            return transaction.get_doc(self)
        self._db._maybe_fail("get", self._path)
        self._db.single_gets += 1
        col = self._path[-2]
        self._db.reads_by_col[col] = self._db.reads_by_col.get(col, 0) + 1
        bucket = self._db._bucket(self._path[:-1])
        return FirestoreSnapshot(self.id, bucket.get(self.id), reference=self, deep_copy=True)

    def set(self, data: Mapping[str, Any], merge: bool = False, timeout: Any = None) -> None:
        _ = timeout
        self._db._maybe_fail("set", self._path)
        self._db._write_path(self._path, data, merge=merge)

    def create(self, data: Mapping[str, Any], timeout: Any = None) -> None:
        _ = timeout
        self._db._maybe_fail("create", self._path)
        bucket = self._db._bucket(self._path[:-1])
        if self.id in bucket:
            raise AlreadyExists(f"Document already exists: {self._path}")
        self._db._write_path(self._path, data, merge=False)

    def delete(self) -> None:
        self._db._maybe_fail("delete", self._path)
        self._db._bucket(self._path[:-1]).pop(self.id, None)


class AlreadyExists(Exception):
    """Lightweight stand-in for google.api_core.exceptions.AlreadyExists."""


class ResourceExhausted(Exception):
    """Lightweight stand-in for google.api_core.exceptions.ResourceExhausted."""


class FirestoreQuery:
    """Composable in-memory query supporting where, order_by, limit, and start_after."""

    def __init__(
        self,
        db: InMemoryFirestoreDb,
        path: tuple[str, ...],
        filters: list[tuple[str, str, Any]] | None = None,
        order_field: str | None = None,
        order_dir: str = "ASCENDING",
        limit_n: int | None = None,
        start_after_id: str | None = None,
    ) -> None:
        self._db = db
        self._path = path
        self._filters = list(filters or [])
        self._order_field = order_field
        self._order_dir = order_dir
        self._limit_n = limit_n
        self._start_after_id = start_after_id
        self.limit_applied: int | None = limit_n

    def where(self, field: Any = None, op: str | None = None, value: Any = None, **kwargs: Any) -> FirestoreQuery:
        _ = kwargs
        filters = self._filters + ([(field, op, value)] if isinstance(field, str) and op is not None else [])
        return FirestoreQuery(
            self._db, self._path, filters, self._order_field, self._order_dir, self._limit_n, self._start_after_id
        )

    def order_by(self, field: str, direction: str = "ASCENDING") -> FirestoreQuery:
        return FirestoreQuery(
            self._db, self._path, self._filters, field, direction, self._limit_n, self._start_after_id
        )

    def limit(self, n: int) -> FirestoreQuery:
        self.limit_applied = n
        return FirestoreQuery(
            self._db, self._path, self._filters, self._order_field, self._order_dir, n, self._start_after_id
        )

    def start_after(self, snap: Any) -> FirestoreQuery:
        return FirestoreQuery(
            self._db, self._path, self._filters, self._order_field, self._order_dir, self._limit_n, snap.id
        )

    def stream(self, timeout: Any = None) -> list[FirestoreSnapshot]:
        _ = timeout
        self._db._maybe_fail("stream", self._path)
        col = self._path[-1]
        self._db.limits_by_col.setdefault(col, []).append(self._limit_n)
        bucket = self._db._bucket(self._path)
        matched: list[tuple[str, dict[str, Any]]] = []
        for doc_id, doc in list(bucket.items()):
            if all(_matches_filter(doc.get(f), op, val) for f, op, val in self._filters):
                matched.append((doc_id, doc))
        if self._order_field:
            reverse = str(self._order_dir).upper().startswith("DESC")
            matched.sort(key=lambda kv: (kv[1].get(self._order_field, 0), kv[0]), reverse=reverse)
        if self._start_after_id is not None:
            for idx, (doc_id, _) in enumerate(matched):
                if doc_id == self._start_after_id:
                    matched = matched[idx + 1 :]
                    break
        if self._limit_n is not None:
            matched = matched[: self._limit_n]
        self._db.reads_by_col[col] = self._db.reads_by_col.get(col, 0) + len(matched)
        self._db.query_reads += len(matched)
        return [
            FirestoreSnapshot(doc_id, doc, reference=FirestoreDocRef(self._db, self._path + (doc_id,)), deep_copy=True)
            for doc_id, doc in matched
        ]


def _matches_filter(actual: Any, op: str, expected: Any) -> bool:
    if op == "==":
        return actual == expected
    if op == "!=":
        return actual != expected
    if actual is None:
        return False
    if op == ">":
        return actual > expected
    if op == ">=":
        return actual >= expected
    if op == "<":
        return actual < expected
    if op == "<=":
        return actual <= expected
    return False


class FirestoreCollectionRef(FirestoreQuery):
    """In-memory collection exposing a live `.docs` dict and stream/get counters."""

    def __init__(self, db: InMemoryFirestoreDb, path: tuple[str, ...]) -> None:
        super().__init__(db, path)
        self.name = path[-1]
        self.stream_calls = 0

    @property
    def docs(self) -> dict[str, dict[str, Any]]:
        return self._db._bucket(self._path)

    def document(self, doc_id: str) -> FirestoreDocRef:
        return FirestoreDocRef(self._db, self._path + (doc_id,))

    def stream(self, timeout: Any = None) -> list[FirestoreSnapshot]:
        self.stream_calls += 1
        return super().stream() if timeout is None else super().stream(timeout=timeout)


class FirestoreBatch:
    """Deferred write batch applied atomically on commit."""

    def __init__(self, db: InMemoryFirestoreDb) -> None:
        self._db = db
        self._ops: list[tuple[str, FirestoreDocRef, dict[str, Any] | None, bool]] = []

    def create(self, ref: FirestoreDocRef, data: Mapping[str, Any]) -> None:
        self._ops.append(("create", ref, copy.deepcopy(dict(data)), False))

    def set(self, ref: FirestoreDocRef, data: Mapping[str, Any], merge: bool = False) -> None:
        self._ops.append(("set", ref, copy.deepcopy(dict(data)), merge))

    def delete(self, ref: FirestoreDocRef) -> None:
        self._ops.append(("delete", ref, None, False))

    def commit(self, timeout: Any = None) -> None:
        _ = timeout
        self._db._maybe_fail("batch_commit", ())
        self._db.batches_committed += 1
        self._db.batch_commit_sizes.append(len(self._ops))
        if self._db.on_batch_commit is not None:
            self._db.on_batch_commit(self._db.batches_committed, self._ops)
        for kind, ref, data, merge in self._ops:
            if kind in ("set", "create") and data is not None:
                self._db._write_path(ref._path, data, merge=merge)
            elif kind == "delete":
                self._db._bucket(ref._path[:-1]).pop(ref.id, None)


class FirestoreTransaction:
    """In-memory transaction supporting commit() and run(fn) patterns."""

    def __init__(self, db: InMemoryFirestoreDb) -> None:
        self._db = db
        self._ops: list[tuple[str, FirestoreDocRef, dict[str, Any] | None, bool]] = []
        self._wrote = False

    def get_doc(self, ref: FirestoreDocRef) -> FirestoreSnapshot:
        if self._wrote:
            raise AssertionError("Firestore transactions require all reads before writes")
        if self._db.fail_on_read_col == ref.col_name:
            raise RuntimeError("Simulated Firestore read failure")
        return FirestoreSnapshot(
            ref.id, self._db._bucket(ref._path[:-1]).get(ref.id), reference=ref, deep_copy=True
        )

    def set(self, ref: FirestoreDocRef, data: Mapping[str, Any], merge: bool = False) -> None:
        self._wrote = True
        self._ops.append(("set", ref, copy.deepcopy(dict(data)), merge))

    def delete(self, ref: FirestoreDocRef) -> None:
        self._wrote = True
        self._ops.append(("delete", ref, None, False))

    def commit(self) -> None:
        self._db._maybe_fail("transaction_commit", ())
        if self._db.fail_on_commit_event_id and any(
            ref.col_name.endswith("_analytics_events") and ref.id == self._db.fail_on_commit_event_id
            for _, ref, _, _ in self._ops
        ):
            raise RuntimeError("Simulated commit failure")
        for kind, ref, data, merge in self._ops:
            if kind == "set" and data is not None:
                self._db._write_path(ref._path, data, merge=merge)
            elif kind == "delete":
                self._db._bucket(ref._path[:-1]).pop(ref.id, None)

    def run(self, fn: Callable[[FirestoreTransaction], Any]) -> Any:
        result = fn(self)
        self.commit()
        return result


class InMemoryFirestoreDb:
    """Configurable in-memory Firestore double with nested collections, counters, and fault hooks."""

    def __init__(self, initial_docs: dict[str, dict[str, dict[str, Any]]] | None = None) -> None:
        self.store: dict[str, dict[str, dict[str, Any]]] = initial_docs if initial_docs is not None else {}
        self._subcols: dict[tuple[str, ...], dict[str, dict[str, Any]]] = {}
        self.cols: dict[tuple[str, ...], FirestoreCollectionRef] = {}
        self.reads_by_col: dict[str, int] = {}
        self.writes_by_col: dict[str, int] = {}
        self.limits_by_col: dict[str, list[int | None]] = {}
        self.single_gets = 0
        self.batch_get_refs = 0
        self.query_reads = 0
        self.writes = 0
        self.get_all_calls: list[int] = []
        self.batch_commit_sizes: list[int] = []
        self.batches_committed = 0
        self.fail_on_op: str | None = None
        self.fail_on_read_col: str | None = None
        self.fail_on_commit_event_id: str | None = None
        self.on_batch_commit: Callable[[int, list[Any]], None] | None = None

    @property
    def total_reads(self) -> int:
        return self.single_gets + self.batch_get_refs + self.query_reads

    def _bucket(self, path: tuple[str, ...]) -> dict[str, dict[str, Any]]:
        if len(path) == 1:
            return self.store.setdefault(path[0], {})
        return self._subcols.setdefault(path, {})

    def _collection_for_path(self, path: tuple[str, ...]) -> FirestoreCollectionRef:
        col = self.cols.get(path)
        if col is None:
            col = FirestoreCollectionRef(self, path)
            self.cols[path] = col
        return col

    def _maybe_fail(self, op: str, path: tuple[str, ...]) -> None:
        if self.fail_on_op == op or self.fail_on_op == "*":
            raise RuntimeError(f"Injected Firestore failure on {op}: {path}")

    def _write_path(self, path: tuple[str, ...], data: Mapping[str, Any], *, merge: bool = False) -> None:
        bucket = self._bucket(path[:-1])
        doc_id = path[-1]
        col = path[-2]
        self.writes += 1
        self.writes_by_col[col] = self.writes_by_col.get(col, 0) + 1
        if merge and isinstance(bucket.get(doc_id), dict):
            merged = copy.deepcopy(bucket[doc_id])
            apply_firestore_merge(merged, data)
            bucket[doc_id] = merged
        else:
            fresh: dict[str, Any] = {}
            apply_firestore_merge(fresh, data)
            bucket[doc_id] = fresh

    def collection(self, name: str) -> FirestoreCollectionRef:
        return self._collection_for_path((name,))

    def get_all(self, refs: list[FirestoreDocRef], timeout: Any = None) -> list[FirestoreSnapshot]:
        _ = timeout
        self._maybe_fail("get_all", ())
        ref_list = list(refs)
        self.get_all_calls.append(len(ref_list))
        self.batch_get_refs += len(ref_list)
        snaps: list[FirestoreSnapshot] = []
        for ref in ref_list:
            col = ref._path[-2]
            self.reads_by_col[col] = self.reads_by_col.get(col, 0) + 1
            snaps.append(
                FirestoreSnapshot(
                    ref.id,
                    self._bucket(ref._path[:-1]).get(ref.id),
                    reference=ref,
                    deep_copy=True,
                )
            )
        return snaps

    def batch(self) -> FirestoreBatch:
        return FirestoreBatch(self)

    def transaction(self) -> FirestoreTransaction:
        return FirestoreTransaction(self)

    def subcollection_stream_calls(self, root_col: str) -> int:
        return sum(
            col.stream_calls
            for path, col in self.cols.items()
            if len(path) > 1 and path[0] == root_col
        )

    def docs_under(self, prefix: tuple[str, ...]) -> list[tuple[str, ...]]:
        found: list[tuple[str, ...]] = []
        for path, bucket in self._subcols.items():
            if path[: len(prefix)] == prefix:
                found.extend(path + (doc_id,) for doc_id in bucket)
        return found


def setup_appcheck_env(
    monkeypatch: Any,
    kid: str = "test-kid-1",
    *,
    project_number: str = "936855916350",
    app_id: str = "1:936855916350:android:faef1568ffc100c3a4a66f",
    require_appcheck: str = "1",
    allow_legacy: str = "0",
) -> str:
    """Configure App Check env vars and JWKS stub, returning a freshly signed token."""
    import security

    security.reset_jwks_cache()
    priv, jwk = generate_rsa_jwk(kid)
    monkeypatch.setattr(security, "_fetch_appcheck_jwks", lambda: {"keys": [jwk]})
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", project_number)
    monkeypatch.setenv("MOVIEBOX_APPCHECK_ALLOWED_APP_IDS", app_id)
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", require_appcheck)
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", allow_legacy)
    return mint_appcheck_token(priv, kid=kid, project_number=project_number, app_id=app_id)


def make_analytics_event(
    event_id: str,
    event_type: str = "screen_viewed",
    *,
    ts_ms: int,
    install_id: str = "inst_aaaaaaaa",
    session_id: str = "sess_aaaaaaaa",
    version_code: int = 97,
    version_name: str = "1.0.97",
    screen_id: str | None = None,
    feature_id: str | None = None,
    error_category: str | None = None,
    http_status: int | None = None,
    metric_name: str | None = None,
    duration_ms: int | None = None,
    is_offline_replay: bool = False,
) -> Any:
    """Build an AnalyticsEventInput with compact defaults."""
    from analytics.models import AnalyticsEventInput

    kwargs: dict[str, Any] = {
        "eventId": event_id,
        "eventType": event_type,
        "installId": install_id,
        "sessionId": session_id,
        "versionCode": version_code,
        "versionName": version_name,
        "timestampMs": ts_ms,
        "isOfflineReplay": is_offline_replay,
    }
    if screen_id is not None:
        kwargs["screenId"] = screen_id
    elif event_type == "screen_viewed":
        kwargs["screenId"] = "movies"
    if feature_id is not None:
        kwargs["featureId"] = feature_id
    elif event_type == "feature_used":
        kwargs["featureId"] = "assistant_chat"
    if error_category is not None:
        kwargs["errorCategory"] = error_category
    elif event_type == "app_error_observed":
        kwargs["errorCategory"] = "playback_error"
    if http_status is not None:
        kwargs["httpStatus"] = http_status
    if metric_name is not None:
        kwargs["metricName"] = metric_name
    if duration_ms is not None:
        kwargs["durationMs"] = duration_ms
    return AnalyticsEventInput(**kwargs)


class FakeMsClock:
    """Thread-safe millisecond clock for watch-party and timing tests."""

    def __init__(self, start_ms: int) -> None:
        self._lock = threading.Lock()
        self.now_ms = int(start_ms)

    def __call__(self) -> int:
        with self._lock:
            return self.now_ms

    def advance(self, delta_ms: int) -> int:
        with self._lock:
            self.now_ms += int(delta_ms)
            return self.now_ms


class MockHttpResponse:
    """Sync HTTP response stub compatible with requests and httpx call sites."""

    def __init__(
        self,
        status_code: int = 200,
        json_data: Any = None,
        *,
        headers: dict[str, str] | None = None,
        url: str = "https://h5-api.aoneroom.com/",
        text: str = "",
        content: bytes | None = None,
    ) -> None:
        self.status_code = status_code
        self._json = json_data if json_data is not None else {}
        self.headers = headers if headers is not None else {"Content-Type": "application/json"}
        self.url = url
        self.history: list[Any] = []
        self.text = text
        self.content = content if content is not None else (b"{}" if status_code == 200 else b"")
        self.is_success = 200 <= status_code < 300

    def json(self) -> Any:
        return self._json


class FakeGitHubClient:
    """Context-manager fake HTTP client wrapping a handler(method, url, headers, kwargs) or handler(Request)."""

    def __init__(self, handler: Callable[..., Any], *, request_object: bool = False) -> None:
        self._handler = handler
        self._request_object = request_object

    def __enter__(self) -> FakeGitHubClient:
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def request(self, method: str, url: str, headers: dict[str, str] | None = None, **kwargs: Any) -> Any:
        if self._request_object:
            return self._handler(httpx.Request(method, url, headers=headers))
        return self._handler(method, url, headers or {}, kwargs)

    def get(self, url: str, headers: dict[str, str] | None = None, **kwargs: Any) -> Any:
        return self.request("GET", url, headers=headers, **kwargs)

    def post(self, url: str, headers: dict[str, str] | None = None, **kwargs: Any) -> Any:
        return self.request("POST", url, headers=headers, **kwargs)


class FakeAsyncStreamResponse:
    """Async streaming response stub supporting aread() and aiter_lines()."""

    def __init__(
        self,
        status_code: int = 200,
        *,
        body: str | bytes = "",
        lines: list[str] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._body = body if isinstance(body, bytes) else body.encode("utf-8")
        self._lines = list(lines or [])
        self.headers = dict(headers or {})

    async def __aenter__(self) -> FakeAsyncStreamResponse:
        return self

    async def __aexit__(self, *args: Any) -> bool:
        return False

    async def aread(self) -> bytes:
        return self._body

    async def aiter_lines(self):
        for line in self._lines:
            yield line


def make_fake_httpx(
    stream_fn: Callable[..., Any],
    *,
    timeout_exc: type[BaseException] = TimeoutError,
    http_error_exc: type[BaseException] = RuntimeError,
) -> Any:
    """Build a minimal httpx-like module exposing Timeout, AsyncClient, TimeoutException, and HTTPError."""

    class _FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

        async def __aenter__(self) -> _FakeAsyncClient:
            return self

        async def __aexit__(self, *args: Any) -> bool:
            return False

        def stream(self, *args: Any, **kwargs: Any) -> Any:
            return stream_fn(*args, **kwargs)

    class _FakeTimeout:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

    class _FakeHttpx:
        Timeout = _FakeTimeout
        AsyncClient = _FakeAsyncClient
        TimeoutException = timeout_exc
        HTTPError = http_error_exc

    return _FakeHttpx


class NonTransactionalFirestore:
    """Delegate Firestore reads and writes while hiding transaction support."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        if name in ("transaction", "sql_transaction"):
            raise AttributeError(name)
        return getattr(self._inner, name)


class JsonResponseStub:
    """Supply a fixed JSON payload for simple upstream response fakes."""

    def __init__(self, payload: Any, *, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.headers: dict[str, str] = {}

    def json(self) -> Any:
        return self._payload


class FakeMonotonicClock:
    """Let gateway tests advance the monotonic clock while using real wall time."""

    def __init__(self, start: float) -> None:
        self.t = start

    def monotonic(self) -> float:
        return self.t

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


def pick_catalog_id_for_shard(target_sid: str, start: int) -> str:
    for number in range(start, start + 1000):
        candidate = f"imdb:tt{number}"
        if _shard_id_for_media_key(candidate) == target_sid:
            return candidate
    raise AssertionError(f"Could not find cid for {target_sid}")


def catalog_redirect(source_id: str, target_id: str) -> dict[str, str]:
    return {
        "fromCanonicalId": source_id,
        "redirectTo": target_id,
        "canonicalId": target_id,
    }


def catalog_shard_seed(
    shard_id: str,
    *,
    records: dict[str, Any],
    canonical_ids: list[str] | None = None,
    record_count: int | None = None,
    migrated: bool = False,
    version: int = 1,
    publish_generation: int | None = None,
) -> dict[str, Any]:
    """Build a stored shard, with overrides for deliberately stale metadata."""
    doc: dict[str, Any] = {
        "shardId": shard_id,
        "schemaVersion": 3,
        "version": version,
        "migratedToPerRecordDocs": migrated,
        "recordCount": len(records) if record_count is None else record_count,
        "canonicalIds": list(records) if canonical_ids is None else canonical_ids,
        "records": records,
    }
    if publish_generation is not None:
        doc["publishGeneration"] = publish_generation
    return doc


def make_notification_event(
    event_id: str,
    outcome: str = "posted",
    *,
    ts_ms: int,
    install_id: str = "inst_notif_1",
    domain: str = "movies_tv",
    category: str = "movies_resume",
    tier: int = 3,
    **extra: Any,
) -> Any:
    """Build a NotificationEventInput with compact defaults."""
    from notifications_intel.models import NotificationEventInput

    return NotificationEventInput(
        eventId=event_id,
        installId=install_id,
        domain=domain,
        category=category,
        tier=tier,
        outcome=outcome,
        timestampMs=ts_ms,
        **extra,
    )


_UNSET = object()


@contextmanager
def reset_testing_repos(
    *,
    analytics: Any = _UNSET,
    config: Any = _UNSET,
    notifications: Any = _UNSET,
    status: Any = _UNSET,
    traffic: Any = _UNSET,
    ei_v3: Any = _UNSET,
    watch_party: Any = _UNSET,
    admin_override: Any = _UNSET,
    api_auth_override: Any = _UNSET,
    reset_quota_breaker: bool = False,
    reset_updates: bool = False,
    reset_jwks: bool = False,
    reset_guest_limits: bool = False,
) -> Iterator[None]:
    """Install testing repository/dependency overrides and restore cleanly."""
    import api
    import firestore_telemetry
    import security
    import updates
    from analytics.repository import set_analytics_repository_for_testing
    from config import auth as config_auth
    from config import service as config_service
    from ei.v3_repository import reset_ei_v3_repository_for_testing
    from notifications_intel.repository import set_notifications_repository_for_testing
    from status_monitoring.repository import set_status_repository_for_testing
    from traffic.store import set_traffic_store_for_testing
    from watch_party.repository import set_watch_party_repository_for_testing

    saved_overrides: dict[Any, Any] = {}
    targets = [
        (analytics, set_analytics_repository_for_testing, None),
        (config, config_service.set_config_repository_for_testing, config_service.reset_config_cache),
        (notifications, set_notifications_repository_for_testing, None),
        (status, set_status_repository_for_testing, None),
        (traffic, set_traffic_store_for_testing, None),
        (ei_v3, reset_ei_v3_repository_for_testing, None),
        (watch_party, set_watch_party_repository_for_testing, None),
    ]
    for value, setter, extra_reset in targets:
        if value is not _UNSET:
            setter(value)
            if extra_reset:
                extra_reset()
    for dep, fn in ((config_auth.require_admin_auth, admin_override), (security.require_api_auth, api_auth_override)):
        if fn is not _UNSET:
            saved_overrides[dep] = api.app.dependency_overrides.get(dep, _UNSET)
            api.app.dependency_overrides[dep] = fn
    if reset_quota_breaker:
        firestore_telemetry.reset_firestore_quota_breaker()
    if reset_updates:
        updates.reset_update_caches()
    if reset_guest_limits:
        security.reset_guest_rate_limits()
    try:
        yield
    finally:
        for dep, prev in saved_overrides.items():
            if prev is _UNSET:
                api.app.dependency_overrides.pop(dep, None)
            else:
                api.app.dependency_overrides[dep] = prev
        for value, setter, extra_reset in targets:
            if value is not _UNSET:
                setter(None)
                if extra_reset:
                    extra_reset()
        if reset_quota_breaker:
            firestore_telemetry.reset_firestore_quota_breaker()
        if reset_updates:
            updates.reset_update_caches()
        if reset_jwks:
            security.reset_jwks_cache()
        if reset_guest_limits:
            security.reset_guest_rate_limits()
