"""Opt-in factories and test doubles shared by API tests."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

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

    def __init__(self, doc_id: str, data: dict[str, Any] | None = None) -> None:
        self.id = doc_id
        self._data = data
        self.exists = data is not None

    def to_dict(self) -> dict[str, Any] | None:
        return dict(self._data) if self._data is not None else None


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
) -> dict[str, Any]:
    """Build a stored shard, with overrides for deliberately stale metadata."""
    return {
        "shardId": shard_id,
        "schemaVersion": 3,
        "version": version,
        "migratedToPerRecordDocs": migrated,
        "recordCount": len(records) if record_count is None else record_count,
        "canonicalIds": list(records) if canonical_ids is None else canonical_ids,
        "records": records,
    }
