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
import re
import sqlite3
import tempfile
import threading
import time
import weakref
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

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
_PRUNE_INTERVAL_MS = 3_600_000  # 1 hour
_NOTIF_RETENTION_MS = 120 * 86_400_000  # 120 days
_PRUNE_SCAN_CHUNK = 500
_PRUNE_MAX_DELETES = 5_000
_META_LAST_PRUNED_AT_MS = "last_pruned_at_ms"


def _extract_expire_at_ms(doc: Dict[str, Any]) -> Optional[int]:
    """Extract expireAt timestamp from a decoded or raw JSON document as epoch ms."""
    exp = doc.get("expireAt")
    if exp is None or isinstance(exp, bool):
        return None
    if isinstance(exp, dict) and _DATETIME_TAG in exp and isinstance(exp[_DATETIME_TAG], str):
        exp = exp[_DATETIME_TAG]
    if isinstance(exp, datetime):
        dt = exp if exp.tzinfo is not None else exp.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    if isinstance(exp, (int, float)):
        # Treat values >= 1e12 as epoch milliseconds, otherwise epoch seconds.
        val = float(exp)
        return int(val if val >= 1_000_000_000_000 else val * 1000)
    if isinstance(exp, str):
        raw = exp.strip()
        if not raw:
            return None
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    return None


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


_SAFE_JSON_FIELD_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")


def _clone_doc(val: Any) -> Any:
    """Fast recursive copy for JSON-like dicts/lists/primitives/datetimes (~5-10x faster than copy.deepcopy)."""
    t = type(val)
    if t is dict:
        return {k: _clone_doc(v) for k, v in val.items()}
    if t is list:
        return [_clone_doc(v) for v in val]
    if t in (str, int, float, bool, type(None), datetime):
        return val
    return copy.deepcopy(val)


def _json_encode_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        dt = obj if obj.tzinfo is not None else obj.replace(tzinfo=timezone.utc)
        return {_DATETIME_TAG: dt.isoformat()}
    return str(obj)


def _encode_value(val: Any) -> Any:
    if isinstance(val, datetime):
        dt = val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
        return {_DATETIME_TAG: dt.isoformat()}
    if isinstance(val, dict):
        return {str(k): _encode_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_encode_value(v) for v in val]
    return val


def _decode_dt_object_hook(d: Dict[str, Any]) -> Any:
    if len(d) == 1 and _DATETIME_TAG in d and isinstance(d[_DATETIME_TAG], str):
        try:
            return datetime.fromisoformat(d[_DATETIME_TAG])
        except Exception:
            return d[_DATETIME_TAG]
    return d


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
    try:
        return json.dumps(data, separators=(",", ":"), default=_json_encode_default)
    except TypeError:
        return json.dumps(_encode_value(data), separators=(",", ":"), default=str)


def _loads_doc(raw: str) -> Dict[str, Any]:
    if _DATETIME_TAG in raw:
        parsed = json.loads(raw, object_hook=_decode_dt_object_hook)
    else:
        parsed = json.loads(raw)
    return parsed if isinstance(parsed, dict) else {}


def _apply_field_value(existing_val: Any, new_val: Any, *, inplace: bool = False) -> Tuple[bool, Any]:
    """Apply a value or Firestore transform. Returns (should_set, resolved_value)."""
    t = type(new_val)
    if t in (str, int, float, bool, type(None), datetime):
        return True, new_val
    if t is dict:
        resolved: Dict[str, Any] = {}
        for k, v in new_val.items():
            ok, sub_v = _apply_field_value(None, v, inplace=inplace)
            if ok:
                resolved[str(k)] = sub_v
        return True, resolved
    if t is list:
        return True, (new_val if inplace else _clone_doc(new_val))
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
        current = existing_val if (inplace and isinstance(existing_val, list)) else (list(existing_val) if isinstance(existing_val, list) else [])
        for item in new_val.values:
            if item not in current:
                current.append(item if inplace else _clone_doc(item))
        return True, current
    if _is_array_remove(new_val):
        current = list(existing_val) if isinstance(existing_val, list) else []
        remove_vals = list(new_val.values)
        return True, [item for item in current if item not in remove_vals]
    return True, (new_val if inplace else _clone_doc(new_val))


def _set_dotted_path(
    target: Dict[str, Any],
    path: str,
    val: Any,
    *,
    inplace: bool = False,
) -> None:
    parts = path.split(".")
    cur = target
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    leaf = parts[-1]
    ok, resolved = _apply_field_value(cur.get(leaf), val, inplace=inplace)
    if ok:
        cur[leaf] = resolved
    else:
        cur.pop(leaf, None)


def _merge_dict(
    base: Dict[str, Any],
    patch: Dict[str, Any],
    *,
    inplace: bool = False,
    expand_dotted: bool = False,
    replace_maps: bool = False,
) -> Dict[str, Any]:
    out = base if inplace else _clone_doc(base)
    for raw_k, val in patch.items():
        k = raw_k if type(raw_k) is str else str(raw_k)
        if expand_dotted and "." in k:
            _set_dotted_path(out, k, val, inplace=inplace)
            continue
        if type(val) is dict:
            if replace_maps:
                ok, resolved = _apply_field_value(None, val, inplace=inplace)
                if ok:
                    out[k] = resolved
                else:
                    out.pop(k, None)
            elif not val:
                out[k] = {}
            else:
                existing = out.get(k)
                if type(existing) is dict:
                    out[k] = _merge_dict(existing, val, inplace=inplace, expand_dotted=False, replace_maps=False)
                else:
                    out[k] = _merge_dict({}, val, inplace=inplace, expand_dotted=False, replace_maps=False)
        else:
            ok, resolved = _apply_field_value(out.get(k), val, inplace=inplace)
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
    if isinstance(left, bool) or isinstance(right, bool):
        if isinstance(left, bool) and isinstance(right, bool):
            return -1 if left < right else (1 if left > right else 0)
        return None
    if isinstance(left, datetime) and isinstance(right, datetime):
        l_dt = left if left.tzinfo is not None else left.replace(tzinfo=timezone.utc)
        r_dt = right if right.tzinfo is not None else right.replace(tzinfo=timezone.utc)
        return -1 if l_dt < r_dt else (1 if l_dt > r_dt else 0)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return -1 if left < right else (1 if left > right else 0)
    if isinstance(left, str) and isinstance(right, str):
        return -1 if left < right else (1 if left > right else 0)
    try:
        return -1 if left < right else (1 if left > right else 0)
    except TypeError:
        return None


def _firestore_eq(a: Any, b: Any) -> bool:
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return a == b


def _matches_filter(
    doc: Dict[str, Any],
    field_path: str,
    op: str,
    target: Any,
    *,
    doc_id: Optional[str] = None,
) -> bool:
    if field_path == "__name__" and doc_id is not None:
        exists, val = True, doc_id
    else:
        exists, val = _get_field_path(doc, field_path)
    if op == "==":
        return exists and _firestore_eq(val, target)
    if op == "!=":
        return exists and not _firestore_eq(val, target)
    if op == "in":
        return exists and isinstance(target, (list, tuple, set)) and any(_firestore_eq(val, t) for t in target)
    if op == "not-in":
        return exists and isinstance(target, (list, tuple, set)) and not any(_firestore_eq(val, t) for t in target)
    if op == "array_contains":
        return exists and isinstance(val, list) and any(_firestore_eq(x, target) for x in val)
    if op == "array_contains_any":
        return (
            exists
            and isinstance(val, list)
            and isinstance(target, (list, tuple, set))
            and any(_firestore_eq(x, t) for x in val for t in target)
        )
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
    def __init__(
        self,
        doc_id: str,
        data: Optional[Dict[str, Any]],
        reference: Optional["SqliteDocumentRef"] = None,
        *,
        _owned: bool = False,
    ) -> None:
        self.id = doc_id
        self._data = (data if _owned else _clone_doc(data)) if data is not None else None
        self.exists = data is not None
        self.reference = reference

    def to_dict(self) -> Optional[Dict[str, Any]]:
        return _clone_doc(self._data) if self._data is not None else None

    def get(self, field_path: str) -> Any:
        if self._data is None:
            return None
        exists, val = _get_field_path(self._data, field_path)
        return _clone_doc(val) if exists else None


class SqliteDocumentRef:
    def __init__(self, client: "SqliteFirestoreClient", collection_path: str, doc_id: str) -> None:
        self._client = client
        self._collection_path = collection_path
        self.id = str(doc_id)
        self.path = f"{collection_path}/{self.id}"

    def collection(self, subcollection_name: str) -> "SqliteCollectionRef":
        return SqliteCollectionRef(self._client, f"{self.path}/{subcollection_name}")

    def get(self, *args: Any, transaction: Any = None, **kwargs: Any) -> SqliteDocumentSnapshot:
        if isinstance(transaction, SqliteTransaction):
            return transaction.get(self)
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
        rows = self._client._scan_collection(
            self._collection_path,
            is_group=self._is_group,
            filters=self._filters,
            limit_hint=(self._limit_n if not self._orderings else None),
        )
        matched: List[Tuple[str, str, Dict[str, Any]]] = []
        limit_early = self._limit_n if not self._orderings else None
        for col_path, doc_id, data in rows:
            if not self._filters or all(_matches_filter(data, fp, op, val, doc_id=doc_id) for fp, op, val in self._filters):
                matched.append((col_path, doc_id, data))
                if limit_early is not None and len(matched) >= limit_early:
                    break

        for field_path, desc in reversed(self._orderings):
            def _extract_sort_val(item: Tuple[str, str, Dict[str, Any]]) -> Tuple[bool, Any]:
                if field_path == "__name__":
                    return True, item[1]
                exists, v = _get_field_path(item[2], field_path)
                if not exists or v is None:
                    return False, None
                if isinstance(v, datetime):
                    dt = v if v.tzinfo is not None else v.replace(tzinfo=timezone.utc)
                    return True, dt.timestamp()
                return True, v

            present: List[Tuple[Any, Tuple[str, str, Dict[str, Any]]]] = []
            missing: List[Tuple[str, str, Dict[str, Any]]] = []
            for item in matched:
                has_val, sort_v = _extract_sort_val(item)
                if has_val:
                    present.append((sort_v, item))
                else:
                    missing.append(item)
            try:
                present.sort(key=lambda pair: pair[0], reverse=desc)
            except TypeError:
                present.sort(key=lambda pair: str(pair[0]), reverse=desc)
            matched = [item for _, item in present] + missing

        if self._limit_n is not None:
            matched = matched[: self._limit_n]

        snaps: List[SqliteDocumentSnapshot] = []
        for col_path, doc_id, data in matched:
            if self._selected_fields is not None:
                projected: Dict[str, Any] = {}
                for fp in self._selected_fields:
                    exists, val = _get_field_path(data, fp)
                    if exists:
                        _set_dotted_path(projected, fp, val, inplace=True)
                out_data = projected
            else:
                out_data = data
            ref = SqliteDocumentRef(self._client, col_path, doc_id)
            snaps.append(SqliteDocumentSnapshot(doc_id, out_data, reference=ref, _owned=True))
        return snaps

    def get(self, *args: Any, **kwargs: Any) -> List[SqliteDocumentSnapshot]:
        return self.stream(*args, **kwargs)

    def count(self, alias: Optional[str] = None) -> "_SqliteCountAggregation":
        return _SqliteCountAggregation(self, alias=alias)


class _SqliteAggregateValue:
    def __init__(self, value: int, alias: Optional[str] = None) -> None:
        self.value = int(value)
        self.alias = alias or "field_1"


class _SqliteCountAggregation:
    def __init__(self, query: SqliteQuery, alias: Optional[str] = None) -> None:
        self._query = query
        self._alias = alias

    def get(self, *args: Any, **kwargs: Any) -> List[List[_SqliteAggregateValue]]:
        if (
            not self._query._filters
            and not self._query._is_group
            and self._query._limit_n is None
            and not self._query._orderings
            and self._query._selected_fields is None
        ):
            conn, needs_lock = self._query._client._get_reader_conn()
            if needs_lock:
                with self._query._client._lock:
                    row = conn.execute(
                        "SELECT COUNT(*) FROM lb_docs WHERE collection = ?",
                        (self._query._collection_path,),
                    ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) FROM lb_docs WHERE collection = ?",
                    (self._query._collection_path,),
                ).fetchone()
            cnt = int(row[0] if row and row[0] is not None else 0)
        else:
            cnt = len(self._query.stream())
        return [[_SqliteAggregateValue(cnt, alias=self._alias)]]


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


class SqliteTransaction:
    """Firestore-compatible atomic transaction backed by SQLite BEGIN IMMEDIATE.

    Supports three usage styles:
    - Context manager: `with db.transaction() as tx:`
    - `@google.cloud.firestore.transactional` decorator (implements `_max_attempts`,
      `_read_only`, `_id`, `_clean_up`, `_begin`, `_commit`, `_rollback`)
    - Callable runner: `db.transaction().run(fn)`
    """

    def __init__(
        self,
        client: "SqliteFirestoreClient",
        *,
        max_attempts: int = 5,
        read_only: bool = False,
    ) -> None:
        self._client = client
        self._max_attempts = max(1, int(max_attempts))
        self._read_only = bool(read_only)
        self._id: Optional[bytes] = None
        self._in_tx = False
        self._lock_held = False

    def _release_lock(self) -> None:
        if self._lock_held:
            self._lock_held = False
            self._client._lock.release()

    def _clean_up(self) -> None:
        if self._in_tx:
            self._rollback()
        else:
            self._release_lock()
        self._id = None

    def _begin(self, retry_id: Optional[bytes] = None) -> None:
        if self._in_tx:
            return
        self._client._lock.acquire()
        self._lock_held = True
        try:
            self._savepoint_name = self._client._tx_begin_locked()
            self._in_tx = True
            self._id = retry_id if retry_id is not None else os.urandom(8)
        except Exception:
            self._in_tx = False
            self._savepoint_name = None
            self._id = None
            self._release_lock()
            raise

    def _commit(self) -> None:
        if not self._in_tx:
            self._release_lock()
            return
        sp_name = getattr(self, "_savepoint_name", None)
        try:
            self._client._tx_commit_locked(sp_name)
            self._in_tx = False
            self._savepoint_name = None
            self._id = None
        except BaseException:
            self._client._tx_rollback_locked(sp_name)
            self._in_tx = False
            self._savepoint_name = None
            self._id = None
            raise
        finally:
            self._release_lock()

    def _rollback(self) -> None:
        if self._in_tx:
            sp_name = getattr(self, "_savepoint_name", None)
            self._client._tx_rollback_locked(sp_name)
            self._in_tx = False
            self._savepoint_name = None
        self._id = None
        self._release_lock()

    def commit(self) -> None:
        self._commit()

    def rollback(self) -> None:
        self._rollback()

    def __enter__(self) -> "SqliteTransaction":
        self._begin()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if exc_type is not None:
            self._rollback()
        else:
            self._commit()
        return False

    def run(self, fn: Callable[["SqliteTransaction"], Any], *args: Any, **kwargs: Any) -> Any:
        with self:
            return fn(self, *args, **kwargs)

    def get(self, doc_ref: SqliteDocumentRef) -> SqliteDocumentSnapshot:
        if self._in_tx:
            row = self._client._conn.execute(
                "SELECT data_json FROM lb_docs WHERE collection = ? AND doc_id = ?",
                (doc_ref._collection_path, doc_ref.id),
            ).fetchone()
            data = _loads_doc(row[0]) if row is not None else None
            return SqliteDocumentSnapshot(doc_ref.id, data, reference=doc_ref, _owned=True)
        return self._client._get_doc(doc_ref._collection_path, doc_ref.id, ref=doc_ref)

    def create(self, doc_ref: SqliteDocumentRef, document_data: Dict[str, Any]) -> None:
        if self._in_tx:
            self._client._apply_op_in_tx(
                "create", doc_ref._collection_path, doc_ref.id, document_data, False, int(time.time() * 1000)
            )
            return
        self._client._create_doc(doc_ref._collection_path, doc_ref.id, document_data)

    def set(self, doc_ref: SqliteDocumentRef, document_data: Dict[str, Any], merge: bool = False) -> None:
        if self._in_tx:
            self._client._apply_op_in_tx(
                "set", doc_ref._collection_path, doc_ref.id, document_data, bool(merge), int(time.time() * 1000)
            )
            return
        self._client._set_doc(doc_ref._collection_path, doc_ref.id, document_data, merge=bool(merge))

    def update(self, doc_ref: SqliteDocumentRef, field_updates: Dict[str, Any]) -> None:
        if self._in_tx:
            self._client._apply_op_in_tx(
                "update", doc_ref._collection_path, doc_ref.id, field_updates, True, int(time.time() * 1000)
            )
            return
        self._client._update_doc(doc_ref._collection_path, doc_ref.id, field_updates)

    def delete(self, doc_ref: SqliteDocumentRef) -> None:
        if self._in_tx:
            self._client._apply_op_in_tx(
                "delete", doc_ref._collection_path, doc_ref.id, None, False, int(time.time() * 1000)
            )
            return
        self._client._delete_doc(doc_ref._collection_path, doc_ref.id)


class SqliteFirestoreClient:
    """Thread-safe, multi-process-safe SQLite WAL Firestore-compatible client."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._is_memory = db_path == ":memory:" or db_path.startswith("file::memory:")
        if not self._is_memory:
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._tx_local = threading.local()
        self._reader_tls = threading.local()
        self._reader_conns_lock = threading.Lock()
        self._reader_conns: List[sqlite3.Connection] = []
        self._closed = False
        self._conn = self._open_conn(read_only=False)
        self._init_schema()

    def _open_conn(self, *, read_only: bool = False) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False, isolation_level=None)
        conn.execute("PRAGMA busy_timeout=15000;")
        if not read_only:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA journal_size_limit=67108864;")
        else:
            conn.execute("PRAGMA query_only=ON;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA cache_size=-32000;")
        try:
            conn.execute("PRAGMA mmap_size=268435456;")
        except sqlite3.Error:
            pass
        return conn

    def _get_reader_conn(self) -> Tuple[sqlite3.Connection, bool]:
        """Return (conn, needs_write_lock). Uses lock-free thread-local WAL reader outside write txs."""
        if self._closed or self._is_memory or getattr(self._tx_local, "depth", 0) > 0:
            if self._closed:
                self._reader_tls.holder = None
                self._reader_tls.conn = None
            return self._conn, True
        holder = getattr(self._reader_tls, "holder", None)
        if holder is not None:
            return holder.conn, False
        rconn = self._open_conn(read_only=True)
        class _ReaderHolder:
            __slots__ = ("conn", "__weakref__")
            def __init__(self, c: sqlite3.Connection) -> None:
                self.conn = c
        holder = _ReaderHolder(rconn)
        conns_lock = self._reader_conns_lock
        conns_list = self._reader_conns
        def _cleanup_reader(c: sqlite3.Connection = rconn) -> None:
            with conns_lock:
                try:
                    conns_list.remove(c)
                except ValueError:
                    pass
            try:
                c.close()
            except Exception:
                pass
        weakref.finalize(holder, _cleanup_reader)
        with self._reader_conns_lock:
            if self._closed:
                try:
                    rconn.close()
                except Exception:
                    pass
                return self._conn, True
            self._reader_conns.append(rconn)
        self._reader_tls.holder = holder
        self._reader_tls.conn = rconn
        return rconn, False

    def _tx_begin_locked(self) -> Optional[str]:
        depth = getattr(self._tx_local, "depth", 0)
        if depth > 0:
            sp_name = f"lb_sp_{depth}"
            self._conn.execute(f"SAVEPOINT {sp_name}")
            self._tx_local.depth = depth + 1
            return sp_name
        self._conn.execute("BEGIN IMMEDIATE")
        self._tx_local.depth = 1
        return None

    def _tx_commit_locked(self, sp_name: Optional[str]) -> None:
        if sp_name is not None:
            self._conn.execute(f"RELEASE SAVEPOINT {sp_name}")
        else:
            self._conn.execute("COMMIT")
        self._tx_local.depth = max(0, getattr(self._tx_local, "depth", 1) - 1)

    def _tx_rollback_locked(self, sp_name: Optional[str]) -> None:
        try:
            if sp_name is not None:
                self._conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                self._conn.execute(f"RELEASE SAVEPOINT {sp_name}")
            else:
                self._conn.execute("ROLLBACK")
        except sqlite3.OperationalError:
            pass
        finally:
            self._tx_local.depth = max(0, getattr(self._tx_local, "depth", 1) - 1)

    def _add_column_if_missing(self, table: str, col_name: str, col_def: str) -> bool:
        cols = {
            str(row[1])
            for row in self._conn.execute(f"PRAGMA table_info({table});").fetchall()
        }
        if col_name in cols:
            return False
        try:
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def};")
            return True
        except sqlite3.OperationalError as exc:
            if "duplicate column name" in str(exc).lower():
                return False
            raise

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS lb_docs (
                        collection TEXT NOT NULL,
                        doc_id TEXT NOT NULL,
                        data_json TEXT NOT NULL,
                        updated_at_ms INTEGER NOT NULL,
                        expire_at_ms INTEGER,
                        collection_leaf TEXT,
                        PRIMARY KEY (collection, doc_id)
                    );
                    """
                )
                added_expire = self._add_column_if_missing("lb_docs", "expire_at_ms", "INTEGER")
                added_leaf = self._add_column_if_missing("lb_docs", "collection_leaf", "TEXT")
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_lb_docs_collection ON lb_docs(collection);"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_lb_docs_expire_at ON lb_docs(expire_at_ms) WHERE expire_at_ms IS NOT NULL;"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_lb_docs_collection_leaf ON lb_docs(collection_leaf);"
                )
                if added_leaf:
                    self._conn.execute(
                        "UPDATE lb_docs SET collection_leaf = "
                        "CASE WHEN instr(collection, '/') > 0 THEN substr(collection, length(collection) - instr(collection, '/') + 1) ELSE collection END "
                        "WHERE collection_leaf IS NULL;"
                    )
                    # Ensure nested multi-slash paths have exact rightmost leaf segment.
                    bad_rows = self._conn.execute(
                        "SELECT rowid, collection FROM lb_docs WHERE collection LIKE '%/%';"
                    ).fetchall()
                    if bad_rows:
                        self._conn.executemany(
                            "UPDATE lb_docs SET collection_leaf = ? WHERE rowid = ?",
                            [(str(c).rsplit("/", 1)[-1], int(rid)) for rid, c in bad_rows],
                        )
                if added_expire:
                    exp_rows = self._conn.execute(
                        "SELECT rowid, data_json FROM lb_docs WHERE data_json LIKE ?",
                        ('%"expireAt"%',),
                    ).fetchall()
                    if exp_rows:
                        updates_exp: List[Tuple[int, int]] = []
                        for rid, raw_j in exp_rows:
                            try:
                                parsed = json.loads(raw_j)
                                if isinstance(parsed, dict):
                                    exp_ms = _extract_expire_at_ms(parsed)
                                    if exp_ms is not None:
                                        updates_exp.append((exp_ms, int(rid)))
                            except Exception:
                                continue
                        if updates_exp:
                            self._conn.executemany(
                                "UPDATE lb_docs SET expire_at_ms = ? WHERE rowid = ?",
                                updates_exp,
                            )
                self._conn.execute("COMMIT")
            except Exception:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.OperationalError:
                    pass
                raise

            # Dedicated indexed analytics / EI / notification rollup tables.
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lb_watch_qualified_days (
                    install_hash TEXT NOT NULL,
                    local_day TEXT NOT NULL,
                    first_install_day TEXT,
                    first_watch_day TEXT,
                    updated_at_ms INTEGER NOT NULL,
                    PRIMARY KEY (install_hash, local_day)
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lb_wqd_local_day ON lb_watch_qualified_days(local_day);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lb_wqd_first_install_day ON lb_watch_qualified_days(first_install_day);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lb_wqd_first_watch_day ON lb_watch_qualified_days(first_watch_day);"
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lb_watch_install_cohorts (
                    install_hash TEXT PRIMARY KEY,
                    install_day TEXT NOT NULL,
                    first_qualified_watch_day TEXT,
                    last_active_day TEXT,
                    last_qualified_watch_day TEXT,
                    app_version TEXT,
                    api_level INTEGER,
                    updated_at_ms INTEGER NOT NULL
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lb_wic_install_day ON lb_watch_install_cohorts(install_day);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lb_wic_first_qualified_watch_day ON lb_watch_install_cohorts(first_qualified_watch_day);"
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lb_watch_funnel_daily (
                    local_day TEXT NOT NULL,
                    entry_point TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    experiment_id TEXT NOT NULL,
                    experiment_arm TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (local_day, entry_point, stage, policy_version, experiment_id, experiment_arm)
                );
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lb_playback_qos_daily (
                    local_day TEXT NOT NULL,
                    metric_key TEXT NOT NULL,
                    dimension_key TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0,
                    sum_ms INTEGER NOT NULL DEFAULT 0,
                    buckets_json TEXT NOT NULL,
                    PRIMARY KEY (local_day, metric_key, dimension_key)
                );
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lb_ei_quality_daily (
                    local_day TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    rail TEXT NOT NULL,
                    position_bucket TEXT NOT NULL,
                    impressions INTEGER NOT NULL DEFAULT 0,
                    opens INTEGER NOT NULL DEFAULT 0,
                    selected INTEGER NOT NULL DEFAULT 0,
                    playback_starts INTEGER NOT NULL DEFAULT 0,
                    first_frames INTEGER NOT NULL DEFAULT 0,
                    meaningful_watches INTEGER NOT NULL DEFAULT 0,
                    qualified_watches INTEGER NOT NULL DEFAULT 0,
                    completions INTEGER NOT NULL DEFAULT 0,
                    watchlist_adds INTEGER NOT NULL DEFAULT 0,
                    dismissals INTEGER NOT NULL DEFAULT 0,
                    likes INTEGER NOT NULL DEFAULT 0,
                    dislikes INTEGER NOT NULL DEFAULT 0,
                    repeat_exposures INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (local_day, strategy, rail, position_bucket)
                );
                """
            )
            self._add_column_if_missing("lb_ei_quality_daily", "selected", "INTEGER NOT NULL DEFAULT 0")

            self._conn.execute(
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
            self._add_column_if_missing("lb_notif_instances", "positive_action", "INTEGER NOT NULL DEFAULT 0")
            self._add_column_if_missing("lb_notif_instances", "negative_action", "INTEGER NOT NULL DEFAULT 0")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lb_notif_instances_day_category ON lb_notif_instances(local_day, category);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lb_notif_instances_updated_at ON lb_notif_instances(updated_at_ms);"
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lb_ei_reaction_daily (
                    local_day TEXT NOT NULL,
                    reaction_type TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (local_day, reaction_type)
                );
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lb_rollup_meta (
                    meta_key TEXT PRIMARY KEY,
                    meta_value TEXT NOT NULL,
                    updated_at_ms INTEGER NOT NULL
                );
                """
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lb_watch_party_rooms (
                    room_id TEXT PRIMARY KEY,
                    invite_token TEXT NOT NULL UNIQUE,
                    party_name TEXT NOT NULL,
                    host_identity_key TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    provider_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    season_number INTEGER,
                    episode_number INTEGER,
                    content_title TEXT NOT NULL,
                    episode_title TEXT,
                    poster_url TEXT,
                    backdrop_url TEXT,
                    release_year TEXT,
                    duration_ms INTEGER NOT NULL,
                    duration_source TEXT NOT NULL,
                    scheduled_start_at_ms INTEGER NOT NULL,
                    playback_started_at_ms INTEGER,
                    state TEXT NOT NULL,
                    passcode_hash TEXT,
                    created_at_ms INTEGER NOT NULL,
                    updated_at_ms INTEGER NOT NULL,
                    completed_at_ms INTEGER,
                    expires_at_ms INTEGER NOT NULL,
                    start_mode TEXT
                );
                """
            )
            self._add_column_if_missing("lb_watch_party_rooms", "start_mode", "TEXT")
            self._add_column_if_missing("lb_watch_party_rooms", "queue_json", "TEXT NOT NULL DEFAULT '[]'")
            self._add_column_if_missing("lb_watch_party_rooms", "queue_position", "INTEGER NOT NULL DEFAULT 0")
            self._add_column_if_missing("lb_watch_party_rooms", "queue_revision", "INTEGER NOT NULL DEFAULT 0")
            # Drop redundant index duplicating UNIQUE(invite_token).
            self._conn.execute("DROP INDEX IF EXISTS idx_lb_wp_rooms_invite_token;")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lb_wp_rooms_host_identity ON lb_watch_party_rooms(host_identity_key);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lb_wp_rooms_state ON lb_watch_party_rooms(state);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lb_wp_rooms_expires_at ON lb_watch_party_rooms(expires_at_ms);"
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lb_watch_party_participants (
                    participant_id TEXT PRIMARY KEY,
                    room_id TEXT NOT NULL,
                    identity_key TEXT NOT NULL,
                    display_alias TEXT NOT NULL,
                    normalized_alias TEXT NOT NULL,
                    is_anonymous INTEGER NOT NULL DEFAULT 0,
                    role TEXT NOT NULL,
                    presence TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    joined_at_ms INTEGER NOT NULL,
                    last_heartbeat_at_ms INTEGER NOT NULL,
                    reported_duration_ms INTEGER,
                    reported_duration_hits INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(room_id, identity_key),
                    UNIQUE(room_id, normalized_alias)
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lb_wp_participants_room_presence ON lb_watch_party_participants(room_id, presence);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lb_wp_participants_identity_presence ON lb_watch_party_participants(identity_key, presence);"
            )

            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lb_watch_party_reactions (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    room_id TEXT NOT NULL,
                    participant_id TEXT NOT NULL,
                    reaction_id TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL,
                    expires_at_ms INTEGER NOT NULL
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lb_wp_reactions_room_event ON lb_watch_party_reactions(room_id, event_id, expires_at_ms);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lb_wp_reactions_expires_at ON lb_watch_party_reactions(expires_at_ms);"
            )

    def close(self) -> None:
        with self._reader_conns_lock:
            self._closed = True
            readers = list(self._reader_conns)
            self._reader_conns.clear()
        for rconn in readers:
            try:
                rconn.close()
            except Exception:
                pass
        with self._lock:
            try:
                self._conn.execute("PRAGMA optimize;")
            except Exception:
                pass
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

    def transaction(self, max_attempts: int = 5, read_only: bool = False) -> SqliteTransaction:
        return SqliteTransaction(self, max_attempts=max_attempts, read_only=read_only)

    def get_connection(self) -> sqlite3.Connection:
        """Return the underlying SQLite WAL connection (callers should coordinate via sql_transaction/execute_sql)."""
        return self._conn

    @contextmanager
    def sql_read(self) -> Iterator[sqlite3.Connection]:
        """Yield a read-only WAL connection (lock-free across reader threads outside write txs)."""
        conn, needs_lock = self._get_reader_conn()
        if needs_lock:
            with self._lock:
                yield conn
        else:
            yield conn

    @contextmanager
    def sql_read_tx(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection inside an explicit read transaction snapshot (BEGIN ... ROLLBACK).

        Safely reuses an already-active transaction so nested calls or callers inside
        sql_transaction() do not issue a nested BEGIN/ROLLBACK.
        """
        conn, needs_lock = self._get_reader_conn()
        if needs_lock:
            with self._lock:
                if getattr(self._tx_local, "depth", 0) > 0 or conn.in_transaction:
                    yield conn
                    return
                conn.execute("BEGIN")
                try:
                    yield conn
                finally:
                    try:
                        conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
        else:
            if conn.in_transaction:
                yield conn
                return
            conn.execute("BEGIN")
            try:
                yield conn
            finally:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass

    @contextmanager
    def sql_transaction(self) -> Iterator[sqlite3.Connection]:
        """Yield the SQLite connection inside a thread-locked BEGIN IMMEDIATE (or nested SAVEPOINT) transaction."""
        with self._lock:
            sp_name = self._tx_begin_locked()
            committed = False
            try:
                yield self._conn
                self._tx_commit_locked(sp_name)
                committed = True
            except BaseException:
                if not committed:
                    self._tx_rollback_locked(sp_name)
                raise

    def execute_sql(self, sql: str, params: Sequence[Any] = ()) -> List[Tuple[Any, ...]]:
        """Execute a single SQL statement safely (using lock-free WAL reader for pure SELECTs)."""
        stripped = sql.lstrip()
        head_tok = stripped.split(None, 1)[0].upper() if stripped else ""
        is_readonly_query = head_tok == "SELECT" or (
            head_tok == "WITH"
            and not re.search(r"\b(INSERT|UPDATE|DELETE|REPLACE)\b", stripped, re.IGNORECASE)
        )
        if is_readonly_query:
            conn, needs_lock = self._get_reader_conn()
            if needs_lock:
                with self._lock:
                    return conn.execute(sql, tuple(params)).fetchall()
            return conn.execute(sql, tuple(params)).fetchall()
        with self._lock:
            cur = self._conn.execute(sql, tuple(params))
            return cur.fetchall()

    def executemany_sql(self, sql: str, seq_of_params: Iterable[Sequence[Any]]) -> int:
        """Execute a parameterized SQL statement for many rows inside BEGIN IMMEDIATE (or nested SAVEPOINT)."""
        rows = [tuple(p) for p in seq_of_params]
        if not rows:
            return 0
        with self._lock:
            sp_name = self._tx_begin_locked()
            committed = False
            try:
                cur = self._conn.executemany(sql, rows)
                self._tx_commit_locked(sp_name)
                committed = True
                return int(cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else len(rows))
            except BaseException:
                if not committed:
                    self._tx_rollback_locked(sp_name)
                raise

    def get_last_pruned_at_ms(self) -> Optional[int]:
        """Return the epoch-ms timestamp of the most recent prune run from lb_rollup_meta, or None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT meta_value FROM lb_rollup_meta WHERE meta_key = ?",
                (_META_LAST_PRUNED_AT_MS,),
            ).fetchone()
        if row is None or row[0] is None:
            return None
        try:
            return int(row[0])
        except (TypeError, ValueError):
            return None

    def prune_expired_docs(self, now_ms: Optional[int] = None, force: bool = False) -> Dict[str, Any]:
        """Delete expired lb_docs (expireAt < now_ms) and lb_notif_instances (>120d).

        Throttled to at most once per hour unless `force=True`. Updates
        `last_pruned_at_ms` in `lb_rollup_meta`.
        """
        current_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        last_pruned = self.get_last_pruned_at_ms()
        if not force and last_pruned is not None and (current_ms - last_pruned) < _PRUNE_INTERVAL_MS:
            return {
                "pruned": False,
                "skipped": True,
                "reason": "throttled",
                "docs_deleted": 0,
                "notif_instances_deleted": 0,
                "watch_party_rooms_deleted": 0,
                "watch_party_reactions_deleted": 0,
                "last_pruned_at_ms": last_pruned,
            }

        docs_deleted = 0
        while docs_deleted < _PRUNE_MAX_DELETES:
            batch_limit = min(_PRUNE_SCAN_CHUNK, _PRUNE_MAX_DELETES - docs_deleted)
            with self._lock:
                sp_name = self._tx_begin_locked()
                committed = False
                try:
                    cur = self._conn.execute(
                        "DELETE FROM lb_docs WHERE rowid IN ("
                        "SELECT rowid FROM lb_docs WHERE expire_at_ms IS NOT NULL AND expire_at_ms < ? LIMIT ?"
                        ")",
                        (current_ms, batch_limit),
                    )
                    self._tx_commit_locked(sp_name)
                    committed = True
                    deleted_now = int(cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else 0)
                    docs_deleted += deleted_now
                except BaseException:
                    if not committed:
                        self._tx_rollback_locked(sp_name)
                    raise
            if deleted_now < batch_limit:
                break

        cutoff_ms = current_ms - _NOTIF_RETENTION_MS
        cutoff_day = datetime.fromtimestamp(cutoff_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        with self._lock:
            sp_name = self._tx_begin_locked()
            committed = False
            try:
                cur1 = self._conn.execute(
                    "DELETE FROM lb_notif_instances WHERE updated_at_ms < ?",
                    (cutoff_ms,),
                )
                cur2 = self._conn.execute(
                    "DELETE FROM lb_notif_instances WHERE local_day < ?",
                    (cutoff_day,),
                )
                notif_deleted = int(cur1.rowcount if cur1.rowcount is not None and cur1.rowcount >= 0 else 0) + int(
                    cur2.rowcount if cur2.rowcount is not None and cur2.rowcount >= 0 else 0
                )
                self._conn.execute(
                    "DELETE FROM lb_watch_party_participants "
                    "WHERE room_id IN (SELECT room_id FROM lb_watch_party_rooms WHERE expires_at_ms < ?)",
                    (current_ms,),
                )
                wp_cur = self._conn.execute(
                    "DELETE FROM lb_watch_party_rooms WHERE expires_at_ms < ?",
                    (current_ms,),
                )
                watch_party_rooms_deleted = int(wp_cur.rowcount if wp_cur.rowcount is not None and wp_cur.rowcount >= 0 else 0)
                rx_cur1 = self._conn.execute(
                    "DELETE FROM lb_watch_party_reactions WHERE expires_at_ms < ?",
                    (current_ms,),
                )
                rx_cur2 = self._conn.execute(
                    "DELETE FROM lb_watch_party_reactions "
                    "WHERE NOT EXISTS (SELECT 1 FROM lb_watch_party_rooms r WHERE r.room_id = lb_watch_party_reactions.room_id AND r.state IN ('SCHEDULED', 'LIVE'))",
                )
                watch_party_reactions_deleted = int(
                    rx_cur1.rowcount if rx_cur1.rowcount is not None and rx_cur1.rowcount >= 0 else 0
                ) + int(rx_cur2.rowcount if rx_cur2.rowcount is not None and rx_cur2.rowcount >= 0 else 0)
                if docs_deleted < _PRUNE_MAX_DELETES:
                    self._conn.execute(
                        "INSERT INTO lb_rollup_meta(meta_key, meta_value, updated_at_ms) "
                        "VALUES (?, ?, ?) "
                        "ON CONFLICT(meta_key) DO UPDATE SET meta_value = excluded.meta_value, updated_at_ms = excluded.updated_at_ms",
                        (_META_LAST_PRUNED_AT_MS, str(current_ms), current_ms),
                    )
                self._tx_commit_locked(sp_name)
                committed = True
            except BaseException:
                if not committed:
                    self._tx_rollback_locked(sp_name)
                raise

        return {
            "pruned": True,
            "skipped": False,
            "reason": "completed",
            "docs_deleted": docs_deleted,
            "notif_instances_deleted": notif_deleted,
            "watch_party_rooms_deleted": watch_party_rooms_deleted,
            "watch_party_reactions_deleted": watch_party_reactions_deleted,
            "last_pruned_at_ms": current_ms,
        }

    def get_all(self, references: Sequence[SqliteDocumentRef], *args: Any, **kwargs: Any) -> List[SqliteDocumentSnapshot]:
        refs = list(references)
        if not refs:
            return []
        by_col: Dict[str, List[str]] = {}
        for ref in refs:
            by_col.setdefault(ref._collection_path, []).append(ref.id)

        raw_by_key: Dict[Tuple[str, str], str] = {}
        conn, needs_lock = self._get_reader_conn()
        if needs_lock:
            with self._lock:
                for col, doc_ids in by_col.items():
                    unique_ids = list(dict.fromkeys(doc_ids))
                    for i in range(0, len(unique_ids), 500):
                        chunk = unique_ids[i : i + 500]
                        placeholders = ",".join("?" for _ in chunk)
                        rows = conn.execute(
                            f"SELECT doc_id, data_json FROM lb_docs WHERE collection = ? AND doc_id IN ({placeholders})",
                            [col, *chunk],
                        ).fetchall()
                        for d_id, raw in rows:
                            raw_by_key[(col, str(d_id))] = raw
        else:
            for col, doc_ids in by_col.items():
                unique_ids = list(dict.fromkeys(doc_ids))
                for i in range(0, len(unique_ids), 500):
                    chunk = unique_ids[i : i + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    rows = conn.execute(
                        f"SELECT doc_id, data_json FROM lb_docs WHERE collection = ? AND doc_id IN ({placeholders})",
                        [col, *chunk],
                    ).fetchall()
                    for d_id, raw in rows:
                        raw_by_key[(col, str(d_id))] = raw

        snaps: List[SqliteDocumentSnapshot] = []
        for ref in refs:
            raw = raw_by_key.get((ref._collection_path, ref.id))
            data = _loads_doc(raw) if raw is not None else None
            snaps.append(SqliteDocumentSnapshot(ref.id, data, reference=ref, _owned=True))
        return snaps

    def _get_doc(self, collection_path: str, doc_id: str, *, ref: SqliteDocumentRef) -> SqliteDocumentSnapshot:
        conn, needs_lock = self._get_reader_conn()
        if needs_lock:
            with self._lock:
                row = conn.execute(
                    "SELECT data_json FROM lb_docs WHERE collection = ? AND doc_id = ?",
                    (collection_path, doc_id),
                ).fetchone()
        else:
            row = conn.execute(
                "SELECT data_json FROM lb_docs WHERE collection = ? AND doc_id = ?",
                (collection_path, doc_id),
            ).fetchone()
        data = _loads_doc(row[0]) if row is not None else None
        return SqliteDocumentSnapshot(doc_id, data, reference=ref, _owned=True)

    @staticmethod
    def _build_sql_filter_clauses(
        filters: Optional[Sequence[Tuple[str, str, Any]]],
    ) -> Tuple[List[str], List[Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if not filters:
            return clauses, params
        for fp, op, val in filters:
            if fp == "__name__":
                if op == "==" and isinstance(val, str):
                    clauses.append("doc_id = ?")
                    params.append(val)
                elif op == "!=" and isinstance(val, str):
                    clauses.append("doc_id != ?")
                    params.append(val)
                elif op in ("<", "<=", ">", ">=") and isinstance(val, str):
                    clauses.append(f"doc_id {op} ?")
                    params.append(val)
                elif op == "in" and isinstance(val, (list, tuple, set)) and 0 < len(val) <= 200 and all(isinstance(x, str) for x in val):
                    placeholders = ",".join("?" for _ in val)
                    clauses.append(f"doc_id IN ({placeholders})")
                    params.extend(val)
                continue
            if not isinstance(fp, str) or not _SAFE_JSON_FIELD_RE.fullmatch(fp):
                continue
            jpath = f"$.{fp}"
            if op in ("<", "<=", ">", ">=") and isinstance(val, (int, float)) and not isinstance(val, bool):
                # Guard SQLite storage-class ordering so TEXT/array/object values never displace
                # real numeric matches when LIMIT is pushed into SQL.
                clauses.append(
                    f"json_type(data_json, ?) IN ('integer', 'real') AND json_extract(data_json, ?) {op} ?"
                )
                params.extend([jpath, jpath, val])
            elif op in ("<", "<=", ">", ">=") and isinstance(val, str):
                clauses.append(
                    f"json_type(data_json, ?) = 'text' AND json_extract(data_json, ?) {op} ?"
                )
                params.extend([jpath, jpath, val])
            elif op == "==" and isinstance(val, str):
                clauses.append("json_type(data_json, ?) = 'text' AND json_extract(data_json, ?) = ?")
                params.extend([jpath, jpath, val])
            elif op == "==" and isinstance(val, (int, float)) and not isinstance(val, bool):
                clauses.append(
                    "json_type(data_json, ?) IN ('integer', 'real') "
                    "AND json_extract(data_json, ?) = ?"
                )
                params.extend([jpath, jpath, val])
            elif op == "==" and isinstance(val, bool):
                clauses.append(
                    "json_type(data_json, ?) IN ('true', 'false') "
                    "AND json_extract(data_json, ?) = ?"
                )
                params.extend([jpath, jpath, 1 if val else 0])
            elif op == "in" and isinstance(val, (list, tuple, set)) and 0 < len(val) <= 200:
                if all(isinstance(x, str) for x in val):
                    placeholders = ",".join("?" for _ in val)
                    clauses.append(
                        f"json_type(data_json, ?) = 'text' AND json_extract(data_json, ?) IN ({placeholders})"
                    )
                    params.extend([jpath, jpath, *val])
                elif all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
                    placeholders = ",".join("?" for _ in val)
                    clauses.append(
                        f"json_type(data_json, ?) IN ('integer', 'real') "
                        f"AND json_extract(data_json, ?) IN ({placeholders})"
                    )
                    params.extend([jpath, jpath, *val])
        return clauses, params

    def _scan_collection(
        self,
        collection_path: str,
        *,
        is_group: bool,
        filters: Optional[Sequence[Tuple[str, str, Any]]] = None,
        limit_hint: Optional[int] = None,
    ) -> List[Tuple[str, str, Dict[str, Any]]]:
        where_parts: List[str] = []
        params: List[Any] = []
        if is_group:
            where_parts.append("collection_leaf = ?")
            params.append(collection_path)
        else:
            where_parts.append("collection = ?")
            params.append(collection_path)

        extra_clauses, extra_params = self._build_sql_filter_clauses(filters)
        where_parts.extend(extra_clauses)
        params.extend(extra_params)

        sql = f"SELECT collection, doc_id, data_json FROM lb_docs WHERE {' AND '.join(where_parts)}"
        # Only push LIMIT into SQL when every filter was pushed down cleanly.
        all_pushed = (not filters) or (len(extra_clauses) == len(filters))
        if limit_hint is not None and all_pushed:
            sql += " LIMIT ?"
            params.append(int(limit_hint))

        conn, needs_lock = self._get_reader_conn()
        if needs_lock:
            with self._lock:
                rows = conn.execute(sql, params).fetchall()
        else:
            rows = conn.execute(sql, params).fetchall()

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
        leaf = col.rsplit("/", 1)[-1]
        if op == "create":
            resolved = _merge_dict({}, payload or {}, inplace=True, expand_dotted=False)
            exp_ms = _extract_expire_at_ms(resolved)
            try:
                self._conn.execute(
                    "INSERT INTO lb_docs(collection, doc_id, data_json, updated_at_ms, expire_at_ms, collection_leaf) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (col, doc_id, _dumps_doc(resolved), now_ms, exp_ms, leaf),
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
            merged = _merge_dict(existing, payload or {}, inplace=True, expand_dotted=True, replace_maps=True)
            exp_ms = _extract_expire_at_ms(merged)
            self._conn.execute(
                "UPDATE lb_docs SET data_json = ?, updated_at_ms = ?, expire_at_ms = ?, collection_leaf = ? "
                "WHERE collection = ? AND doc_id = ?",
                (_dumps_doc(merged), now_ms, exp_ms, leaf, col, doc_id),
            )
            return
        if op == "set":
            if merge:
                row = self._conn.execute(
                    "SELECT data_json FROM lb_docs WHERE collection = ? AND doc_id = ?",
                    (col, doc_id),
                ).fetchone()
                existing = _loads_doc(row[0]) if row is not None else {}
                final_doc = _merge_dict(existing, payload or {}, inplace=True, expand_dotted=False, replace_maps=False)
            else:
                final_doc = _merge_dict({}, payload or {}, inplace=True, expand_dotted=False, replace_maps=False)
            exp_ms = _extract_expire_at_ms(final_doc)
            self._conn.execute(
                "INSERT INTO lb_docs(collection, doc_id, data_json, updated_at_ms, expire_at_ms, collection_leaf) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(collection, doc_id) DO UPDATE SET "
                "data_json = excluded.data_json, updated_at_ms = excluded.updated_at_ms, "
                "expire_at_ms = excluded.expire_at_ms, collection_leaf = excluded.collection_leaf",
                (col, doc_id, _dumps_doc(final_doc), now_ms, exp_ms, leaf),
            )

    def _create_doc(self, col: str, doc_id: str, data: Dict[str, Any]) -> None:
        now_ms = int(time.time() * 1000)
        with self._lock:
            sp_name = self._tx_begin_locked()
            committed = False
            try:
                self._apply_op_in_tx("create", col, doc_id, data, False, now_ms)
                self._tx_commit_locked(sp_name)
                committed = True
            except BaseException:
                if not committed:
                    self._tx_rollback_locked(sp_name)
                raise

    def _set_doc(self, col: str, doc_id: str, data: Dict[str, Any], *, merge: bool) -> None:
        now_ms = int(time.time() * 1000)
        with self._lock:
            sp_name = self._tx_begin_locked()
            committed = False
            try:
                self._apply_op_in_tx("set", col, doc_id, data, merge, now_ms)
                self._tx_commit_locked(sp_name)
                committed = True
            except BaseException:
                if not committed:
                    self._tx_rollback_locked(sp_name)
                raise

    def _update_doc(self, col: str, doc_id: str, updates: Dict[str, Any]) -> None:
        now_ms = int(time.time() * 1000)
        with self._lock:
            sp_name = self._tx_begin_locked()
            committed = False
            try:
                self._apply_op_in_tx("update", col, doc_id, updates, True, now_ms)
                self._tx_commit_locked(sp_name)
                committed = True
            except BaseException:
                if not committed:
                    self._tx_rollback_locked(sp_name)
                raise

    def _delete_doc(self, col: str, doc_id: str) -> None:
        with self._lock:
            sp_name = self._tx_begin_locked()
            committed = False
            try:
                self._apply_op_in_tx("delete", col, doc_id, None, False, int(time.time() * 1000))
                self._tx_commit_locked(sp_name)
                committed = True
            except BaseException:
                if not committed:
                    self._tx_rollback_locked(sp_name)
                raise

    def _commit_batch(self, ops: List[Tuple[str, SqliteDocumentRef, Optional[Dict[str, Any]], bool]]) -> None:
        now_ms = int(time.time() * 1000)
        with self._lock:
            sp_name = self._tx_begin_locked()
            committed = False
            try:
                for op, ref, payload, merge in ops:
                    self._apply_op_in_tx(op, ref._collection_path, ref.id, payload, merge, now_ms)
                self._tx_commit_locked(sp_name)
                committed = True
            except BaseException:
                if not committed:
                    self._tx_rollback_locked(sp_name)
                raise
