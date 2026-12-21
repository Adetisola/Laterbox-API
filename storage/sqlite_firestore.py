"""Drop-in SQLite WAL document store implementing the Firestore client subset
used by Laterbox-API repositories (analytics, notifications_intel,
status_monitoring, ei v2, and ei v3).

Design goals:
- Zero external RAM/container overhead (runs inside the Python process with WAL).
- Safe across multiple Uvicorn worker processes (WAL + busy_timeout=10000ms +
  BEGIN IMMEDIATE atomic transactions).
- Preserves Firestore semantics: `AlreadyExists` on `create()`, `Increment`,
  `ArrayUnion`, `ArrayRemove`, `DELETE_FIELD`, `SERVER_TIMESTAMP`, dotted paths,
  hierarchical subcollections, `get_all()`, `where()`/`order_by()`/`limit()`,
  and atomic `batch().commit()`.
"""

from __future__ import annotations

import copy
import json
import os
import sqlite3
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from google.api_core.exceptions import AlreadyExists as _GoogleAlreadyExists
    from google.api_core.exceptions import NotFound as _GoogleNotFound
except Exception:  # pragma: no cover - fallback when google-api-core isn't installed
    class _GoogleAlreadyExists(Exception):
        pass

    class _GoogleNotFound(Exception):
        pass


_DATETIME_TAG = "__lb_dt__"
_CLIENT_LOCK = threading.Lock()
_CLIENTS: Dict[str, "SqliteFirestoreClient"] = {}


def is_sqlite_backend_enabled() -> bool:
    """Return True when high-volume repositories should use persistent SQLite WAL."""
    raw = os.environ.get("LATERBOX_DATA_BACKEND", "").strip().lower()
    return raw in ("sqlite", "sqlite_wal", "local")


def resolve_default_sqlite_db_path() -> str:
    explicit = os.environ.get("LATERBOX_SQLITE_DB_PATH", "").strip()
    if explicit:
        return explicit
    from traffic.classifier import resolve_deployment_environment

    env = resolve_deployment_environment()
    preferred_dir = Path("/var/lib/laterbox")
    try:
        if preferred_dir.exists() and os.access(preferred_dir, os.W_OK):
            return str(preferred_dir / f"laterbox-{env}.db")
    except Exception:
        pass
    return str(Path(tempfile.gettempdir()) / f"laterbox-{env}.db")


def get_sqlite_firestore_client(db_path: Optional[str] = None) -> "SqliteFirestoreClient":
    path = db_path or resolve_default_sqlite_db_path()
    with _CLIENT_LOCK:
        existing = _CLIENTS.get(path)
        if existing is not None:
            return existing
        client = SqliteFirestoreClient(path)
        _CLIENTS[path] = client
        return client


def reset_sqlite_firestore_clients_for_testing() -> None:
    with _CLIENT_LOCK:
        for client in _CLIENTS.values():
            try:
                client.close()
            except Exception:
                pass
        _CLIENTS.clear()


# ---------------------------------------------------------------------------
# Transform & JSON serialization helpers
# ---------------------------------------------------------------------------

def _is_increment(val: Any) -> bool:
    return type(val).__name__ == "Increment" and hasattr(val, "value")


def _is_array_union(val: Any) -> bool:
    return type(val).__name__ == "ArrayUnion" and hasattr(val, "values")


def _is_array_remove(val: Any) -> bool:
    return type(val).__name__ == "ArrayRemove" and hasattr(val, "values")


def _is_delete_field(val: Any) -> bool:
    name = type(val).__name__
    if name == "Sentinel":
        desc = getattr(val, "description", "") or str(val)
        return "DELETE_FIELD" in desc or "delete" in desc.lower()
    return False


def _is_server_timestamp(val: Any) -> bool:
    name = type(val).__name__
    if name == "Sentinel":
        desc = getattr(val, "description", "") or str(val)
        return "SERVER_TIMESTAMP" in desc or "timestamp" in desc.lower()
    return False


def _encode_value(val: Any) -> Any:
    if isinstance(val, datetime):
        dt = val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
        return {_DATETIME_TAG: dt.isoformat()}
    if isinstance(val, dict):
        return {str(k): _encode_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_encode_value(v) for v in val]
    return val


def _decode_value(val: Any) -> Any:
    if isinstance(val, dict):
        if len(val) == 1 and _DATETIME_TAG in val and isinstance(val[_DATETIME_TAG], str):
            try:
                return datetime.fromisoformat(val[_DATETIME_TAG])
            except Exception:
                return val[_DATETIME_TAG]
        return {k: _decode_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_decode_value(v) for v in val]
    return val


def _dumps_doc(data: Dict[str, Any]) -> str:
    return json.dumps(_encode_value(data), separators=(",", ":"), default=str)


def _loads_doc(raw: str) -> Dict[str, Any]:
    parsed = json.loads(raw)
    decoded = _decode_value(parsed)
    return decoded if isinstance(decoded, dict) else {}


def _apply_field_value(existing_val: Any, new_val: Any) -> Tuple[bool, Any]:
    """Apply a value or Firestore transform. Returns (should_set, resolved_value)."""
    if _is_delete_field(new_val):
        return False, None
    if _is_server_timestamp(new_val):
        return True, datetime.now(timezone.utc)
    if _is_increment(new_val):
        delta = new_val.value
        base = existing_val if isinstance(existing_val, (int, float)) and not isinstance(existing_val, bool) else 0
        if isinstance(base, float) or isinstance(delta, float):
            return True, float(base) + float(delta)
        return True, int(base) + int(delta)
    if _is_array_union(new_val):
        current = list(existing_val) if isinstance(existing_val, list) else []
        for item in new_val.values:
            if item not in current:
                current.append(copy.deepcopy(item))
        return True, current
    if _is_array_remove(new_val):
        current = list(existing_val) if isinstance(existing_val, list) else []
        remove_vals = list(new_val.values)
        return True, [item for item in current if item not in remove_vals]
    if isinstance(new_val, dict):
        # Resolve nested transforms inside brand-new dict values
        resolved: Dict[str, Any] = {}
        for k, v in new_val.items():
            ok, sub_v = _apply_field_value(None, v)
            if ok:
                resolved[str(k)] = sub_v
        return True, resolved
    return True, copy.deepcopy(new_val)


def _set_dotted_path(target: Dict[str, Any], path: str, val: Any) -> None:
    parts = path.split(".")
    cur = target
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    leaf = parts[-1]
    ok, resolved = _apply_field_value(cur.get(leaf), val)
    if ok:
        cur[leaf] = resolved
    else:
        cur.pop(leaf, None)


def _merge_dict(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for raw_k, val in patch.items():
        k = str(raw_k)
        if "." in k:
            _set_dotted_path(out, k, val)
            continue
        if isinstance(val, dict) and not any(
            fn(val) for fn in (_is_increment, _is_array_union, _is_array_remove, _is_delete_field, _is_server_timestamp)
        ):
            existing = out.get(k)
            if isinstance(existing, dict):
                out[k] = _merge_dict(existing, val)
            else:
                out[k] = _merge_dict({}, val)
        else:
            ok, resolved = _apply_field_value(out.get(k), val)
            if ok:
                out[k] = resolved
            else:
                out.pop(k, None)
    return out


def _get_field_path(doc: Dict[str, Any], field_path: str) -> Tuple[bool, Any]:
    cur: Any = doc
    for part in field_path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur


def _compare_values(left: Any, right: Any) -> Optional[int]:
    if left is None or right is None:
        return None
    if isinstance(left, datetime) and isinstance(right, datetime):
        l_dt = left if left.tzinfo is not None else left.replace(tzinfo=timezone.utc)
        r_dt = right if right.tzinfo is not None else right.replace(tzinfo=timezone.utc)
        return -1 if l_dt < r_dt else (1 if l_dt > r_dt else 0)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)) and not isinstance(left, bool) and not isinstance(right, bool):
        return -1 if left < right else (1 if left > right else 0)
    if isinstance(left, str) and isinstance(right, str):
        return -1 if left < right else (1 if left > right else 0)
    try:
        return -1 if left < right else (1 if left > right else 0)
    except TypeError:
        return None


def _matches_filter(doc: Dict[str, Any], field_path: str, op: str, target: Any) -> bool:
    exists, val = _get_field_path(doc, field_path)
    if op == "==":
        return exists and val == target
    if op == "!=":
        return (not exists) or val != target
    if op == "in":
        return exists and isinstance(target, (list, tuple, set)) and val in target
    if op == "not-in":
        return (not exists) or (isinstance(target, (list, tuple, set)) and val not in target)
    if op == "array_contains":
        return exists and isinstance(val, list) and target in val
    if op == "array_contains_any":
        return exists and isinstance(val, list) and isinstance(target, (list, tuple, set)) and any(x in val for x in target)
    if not exists:
        return False
    cmp_res = _compare_values(val, target)
    if cmp_res is None:
        return False
    if op == "<":
        return cmp_res < 0
    if op == "<=":
        return cmp_res <= 0
    if op == ">":
        return cmp_res > 0
    if op == ">=":
        return cmp_res >= 0
    return False


# ---------------------------------------------------------------------------
# Firestore-compatible Document / Snapshot / Query / Batch / Client classes
# ---------------------------------------------------------------------------

class SqliteDocumentSnapshot:
    def __init__(self, doc_id: str, data: Optional[Dict[str, Any]], reference: Optional["SqliteDocumentRef"] = None) -> None:
        self.id = doc_id
        self._data = copy.deepcopy(data) if data is not None else None
        self.exists = data is not None
        self.reference = reference

    def to_dict(self) -> Optional[Dict[str, Any]]:
        return copy.deepcopy(self._data) if self._data is not None else None

    def get(self, field_path: str) -> Any:
        if self._data is None:
            return None
        exists, val = _get_field_path(self._data, field_path)
        return copy.deepcopy(val) if exists else None


class SqliteDocumentRef:
    def __init__(self, client: "SqliteFirestoreClient", collection_path: str, doc_id: str) -> None:
        self._client = client
        self._collection_path = collection_path
        self.id = str(doc_id)
        self.path = f"{collection_path}/{self.id}"

    def collection(self, subcollection_name: str) -> "SqliteCollectionRef":
        return SqliteCollectionRef(self._client, f"{self.path}/{subcollection_name}")

    def get(self, *args: Any, **kwargs: Any) -> SqliteDocumentSnapshot:
        return self._client._get_doc(self._collection_path, self.id, ref=self)

    def create(self, document_data: Dict[str, Any], *args: Any, **kwargs: Any) -> None:
        self._client._create_doc(self._collection_path, self.id, document_data)

    def set(self, document_data: Dict[str, Any], merge: bool = False, *args: Any, **kwargs: Any) -> None:
        self._client._set_doc(self._collection_path, self.id, document_data, merge=bool(merge))

    def update(self, field_updates: Dict[str, Any], *args: Any, **kwargs: Any) -> None:
        self._client._update_doc(self._collection_path, self.id, field_updates)

    def delete(self, *args: Any, **kwargs: Any) -> None:
        self._client._delete_doc(self._collection_path, self.id)


class SqliteQuery:
    def __init__(
        self,
        client: "SqliteFirestoreClient",
        collection_path: str,
        *,
        is_group: bool = False,
        filters: Optional[List[Tuple[str, str, Any]]] = None,
        orderings: Optional[List[Tuple[str, bool]]] = None,
        limit_n: Optional[int] = None,
        selected_fields: Optional[List[str]] = None,
    ) -> None:
        self._client = client
        self._collection_path = collection_path
        self._is_group = is_group
        self._filters = list(filters or [])
        self._orderings = list(orderings or [])
        self._limit_n = limit_n
        self._selected_fields = list(selected_fields) if selected_fields is not None else None

    def where(self, field_path: Optional[str] = None, op_string: Optional[str] = None, value: Any = None, *, filter: Any = None) -> "SqliteQuery":
        new_filters = list(self._filters)
        if filter is not None:
            f_path = getattr(filter, "field_path", None)
            f_op = getattr(filter, "op_string", None)
            f_val = getattr(filter, "value", None)
            if f_path is not None and f_op is not None:
                new_filters.append((str(f_path), str(f_op), f_val))
        elif field_path is not None and op_string is not None:
            new_filters.append((str(field_path), str(op_string), value))
        return SqliteQuery(
            self._client,
            self._collection_path,
            is_group=self._is_group,
            filters=new_filters,
            orderings=self._orderings,
            limit_n=self._limit_n,
            selected_fields=self._selected_fields,
        )

    def order_by(self, field_path: str, direction: Any = "ASCENDING") -> "SqliteQuery":
        desc = "DESC" in str(direction).upper()
        new_orderings = list(self._orderings) + [(str(field_path), desc)]
        return SqliteQuery(
            self._client,
            self._collection_path,
            is_group=self._is_group,
            filters=self._filters,
            orderings=new_orderings,
            limit_n=self._limit_n,
            selected_fields=self._selected_fields,
        )

    def limit(self, count: int) -> "SqliteQuery":
        return SqliteQuery(
            self._client,
            self._collection_path,
            is_group=self._is_group,
            filters=self._filters,
            orderings=self._orderings,
            limit_n=max(0, int(count)),
            selected_fields=self._selected_fields,
        )

    def select(self, field_paths: Iterable[str]) -> "SqliteQuery":
        return SqliteQuery(
            self._client,
            self._collection_path,
            is_group=self._is_group,
            filters=self._filters,
            orderings=self._orderings,
            limit_n=self._limit_n,
            selected_fields=[str(f) for f in field_paths],
        )

    def stream(self, *args: Any, **kwargs: Any) -> List[SqliteDocumentSnapshot]:
        rows = self._client._scan_collection(self._collection_path, is_group=self._is_group)
        matched: List[Tuple[str, str, Dict[str, Any]]] = []
        for col_path, doc_id, data in rows:
            if all(_matches_filter(data, fp, op, val) for fp, op, val in self._filters):
                matched.append((col_path, doc_id, data))

        for field_path, desc in reversed(self._orderings):
            def _sort_key(item: Tuple[str, str, Dict[str, Any]]):
                exists, v = _get_field_path(item[2], field_path)
                if not exists or v is None:
                    return (1, "")
                if isinstance(v, datetime):
                    dt = v if v.tzinfo is not None else v.replace(tzinfo=timezone.utc)
                    return (0, dt.timestamp())
                return (0, v)
            try:
                matched.sort(key=_sort_key, reverse=desc)
            except TypeError:
                matched.sort(key=lambda item: str(_get_field_path(item[2], field_path)[1]), reverse=desc)

        if self._limit_n is not None:
            matched = matched[: self._limit_n]

        snaps: List[SqliteDocumentSnapshot] = []
        for col_path, doc_id, data in matched:
            if self._selected_fields is not None:
                projected: Dict[str, Any] = {}
                for fp in self._selected_fields:
                    exists, val = _get_field_path(data, fp)
                    if exists:
                        _set_dotted_path(projected, fp, val)
                out_data = projected
            else:
                out_data = data
            ref = SqliteDocumentRef(self._client, col_path, doc_id)
            snaps.append(SqliteDocumentSnapshot(doc_id, out_data, reference=ref))
        return snaps

    def get(self, *args: Any, **kwargs: Any) -> List[SqliteDocumentSnapshot]:
        return self.stream(*args, **kwargs)


class SqliteCollectionRef(SqliteQuery):
    def __init__(self, client: "SqliteFirestoreClient", collection_path: str) -> None:
        super().__init__(client, collection_path, is_group=False)
        self.id = collection_path.rsplit("/", 1)[-1]

    def document(self, document_id: Optional[str] = None) -> SqliteDocumentRef:
        doc_id = str(document_id) if document_id else f"auto_{int(time.time() * 1000)}_{os.urandom(4).hex()}"
        return SqliteDocumentRef(self._client, self._collection_path, doc_id)


class SqliteWriteBatch:
    def __init__(self, client: "SqliteFirestoreClient") -> None:
        self._client = client
        self._ops: List[Tuple[str, SqliteDocumentRef, Optional[Dict[str, Any]], bool]] = []

    def create(self, reference: SqliteDocumentRef, document_data: Dict[str, Any]) -> None:
        self._ops.append(("create", reference, document_data, False))

    def set(self, reference: SqliteDocumentRef, document_data: Dict[str, Any], merge: bool = False) -> None:
        self._ops.append(("set", reference, document_data, bool(merge)))

    def update(self, reference: SqliteDocumentRef, field_updates: Dict[str, Any]) -> None:
        self._ops.append(("update", reference, field_updates, True))

    def delete(self, reference: SqliteDocumentRef) -> None:
        self._ops.append(("delete", reference, None, False))

    def commit(self, *args: Any, **kwargs: Any) -> List[Any]:
        if not self._ops:
            return []
        self._client._commit_batch(self._ops)
        self._ops.clear()
        return []


class SqliteFirestoreClient:
    """Thread-safe, multi-process-safe SQLite WAL Firestore-compatible client."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = self._open_conn()
        self._init_schema()

    def _open_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lb_docs (
                    collection TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    updated_at_ms INTEGER NOT NULL,
                    PRIMARY KEY (collection, doc_id)
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lb_docs_collection ON lb_docs(collection);"
            )

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def collection(self, collection_path: str) -> SqliteCollectionRef:
        return SqliteCollectionRef(self, str(collection_path).strip("/"))

    def collection_group(self, collection_id: str) -> SqliteQuery:
        return SqliteQuery(self, str(collection_id).strip("/"), is_group=True)

    def batch(self) -> SqliteWriteBatch:
        return SqliteWriteBatch(self)

    def get_all(self, references: Sequence[SqliteDocumentRef], *args: Any, **kwargs: Any) -> List[SqliteDocumentSnapshot]:
        refs = list(references)
        if not refs:
            return []
        with self._lock:
            snaps: List[SqliteDocumentSnapshot] = []
            for ref in refs:
                row = self._conn.execute(
                    "SELECT data_json FROM lb_docs WHERE collection = ? AND doc_id = ?",
                    (ref._collection_path, ref.id),
                ).fetchone()
                data = _loads_doc(row[0]) if row is not None else None
                snaps.append(SqliteDocumentSnapshot(ref.id, data, reference=ref))
            return snaps

    def _get_doc(self, collection_path: str, doc_id: str, *, ref: SqliteDocumentRef) -> SqliteDocumentSnapshot:
        with self._lock:
            row = self._conn.execute(
                "SELECT data_json FROM lb_docs WHERE collection = ? AND doc_id = ?",
                (collection_path, doc_id),
            ).fetchone()
        data = _loads_doc(row[0]) if row is not None else None
        return SqliteDocumentSnapshot(doc_id, data, reference=ref)

    def _scan_collection(self, collection_path: str, *, is_group: bool) -> List[Tuple[str, str, Dict[str, Any]]]:
        with self._lock:
            if is_group:
                rows = self._conn.execute(
                    "SELECT collection, doc_id, data_json FROM lb_docs WHERE collection = ? OR collection LIKE ?",
                    (collection_path, f"%/{collection_path}"),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT collection, doc_id, data_json FROM lb_docs WHERE collection = ?",
                    (collection_path,),
                ).fetchall()
        out: List[Tuple[str, str, Dict[str, Any]]] = []
        for col, doc_id, raw in rows:
            try:
                out.append((col, doc_id, _loads_doc(raw)))
            except Exception:
                continue
        return out

    def _apply_op_in_tx(self, op: str, col: str, doc_id: str, payload: Optional[Dict[str, Any]], merge: bool, now_ms: int) -> None:
        if op == "delete":
            self._conn.execute("DELETE FROM lb_docs WHERE collection = ? AND doc_id = ?", (col, doc_id))
            return
        if op == "create":
            resolved = _merge_dict({}, payload or {})
            try:
                self._conn.execute(
                    "INSERT INTO lb_docs(collection, doc_id, data_json, updated_at_ms) VALUES (?, ?, ?, ?)",
                    (col, doc_id, _dumps_doc(resolved), now_ms),
                )
            except sqlite3.IntegrityError as exc:
                raise _GoogleAlreadyExists(f"Document already exists: {col}/{doc_id}") from exc
            return
        if op == "update":
            row = self._conn.execute(
                "SELECT data_json FROM lb_docs WHERE collection = ? AND doc_id = ?",
                (col, doc_id),
            ).fetchone()
            if row is None:
                raise _GoogleNotFound(f"Document not found: {col}/{doc_id}")
            existing = _loads_doc(row[0])
            merged = _merge_dict(existing, payload or {})
            self._conn.execute(
                "UPDATE lb_docs SET data_json = ?, updated_at_ms = ? WHERE collection = ? AND doc_id = ?",
                (_dumps_doc(merged), now_ms, col, doc_id),
            )
            return
        if op == "set":
            if merge:
                row = self._conn.execute(
                    "SELECT data_json FROM lb_docs WHERE collection = ? AND doc_id = ?",
                    (col, doc_id),
                ).fetchone()
                existing = _loads_doc(row[0]) if row is not None else {}
                final_doc = _merge_dict(existing, payload or {})
            else:
                final_doc = _merge_dict({}, payload or {})
            self._conn.execute(
                "INSERT INTO lb_docs(collection, doc_id, data_json, updated_at_ms) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(collection, doc_id) DO UPDATE SET data_json = excluded.data_json, updated_at_ms = excluded.updated_at_ms",
                (col, doc_id, _dumps_doc(final_doc), now_ms),
            )

    def _create_doc(self, col: str, doc_id: str, data: Dict[str, Any]) -> None:
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._apply_op_in_tx("create", col, doc_id, data, False, now_ms)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _set_doc(self, col: str, doc_id: str, data: Dict[str, Any], *, merge: bool) -> None:
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._apply_op_in_tx("set", col, doc_id, data, merge, now_ms)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _update_doc(self, col: str, doc_id: str, updates: Dict[str, Any]) -> None:
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._apply_op_in_tx("update", col, doc_id, updates, True, now_ms)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _delete_doc(self, col: str, doc_id: str) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._apply_op_in_tx("delete", col, doc_id, None, False, int(time.time() * 1000))
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _commit_batch(self, ops: List[Tuple[str, SqliteDocumentRef, Optional[Dict[str, Any]], bool]]) -> None:
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for op, ref, payload, merge in ops:
                    self._apply_op_in_tx(op, ref._collection_path, ref.id, payload, merge, now_ms)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
