"""Persistent Firestore repository and deterministic in-memory repository for Laterbox configuration."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import threading
import uuid
from typing import Any, Dict, List, Optional, Protocol

from fastapi import HTTPException

from config.assets import ValidatedHeroAsset
from config.auth import get_firebase_app
from config.models import (
    AdminPrincipal,
    AuditEventRecord,
    CONFIG_SCHEMA_VERSION,
    ConfigPayload,
    DraftConfigRecord,
    HeroAssetMetadata,
    PublishedConfigRecord,
    RevisionRecord,
    default_config_payload,
    utc_now_iso,
)
from config.validation import compute_config_diff, validate_config_payload

_SDK_SENTINEL = object()
_fb_firestore_mod: Any = _SDK_SENTINEL
_api_core_exceptions_mod: Any = _SDK_SENTINEL
_requests_mod: Any = _SDK_SENTINEL
_firestore_v1_bundle: Any = _SDK_SENTINEL
_sdk_import_lock = threading.Lock()


def _get_fb_firestore() -> Any:
    global _fb_firestore_mod
    if _fb_firestore_mod is not _SDK_SENTINEL:
        return _fb_firestore_mod
    with _sdk_import_lock:
        if _fb_firestore_mod is _SDK_SENTINEL:
            try:
                from firebase_admin import firestore as fb_firestore
                _fb_firestore_mod = fb_firestore
            except Exception:  # pragma: no cover
                _fb_firestore_mod = None
    return _fb_firestore_mod


def _get_api_core_exceptions() -> Any:
    global _api_core_exceptions_mod
    if _api_core_exceptions_mod is not _SDK_SENTINEL:
        return _api_core_exceptions_mod
    with _sdk_import_lock:
        if _api_core_exceptions_mod is _SDK_SENTINEL:
            try:
                from google.api_core import exceptions as api_core_exceptions
                _api_core_exceptions_mod = api_core_exceptions
            except Exception:  # pragma: no cover
                _api_core_exceptions_mod = None
    return _api_core_exceptions_mod


def _get_requests_lib() -> Any:
    global _requests_mod
    if _requests_mod is not _SDK_SENTINEL:
        return _requests_mod
    with _sdk_import_lock:
        if _requests_mod is _SDK_SENTINEL:
            try:
                import requests as _requests_lib
                _requests_mod = _requests_lib
            except Exception:  # pragma: no cover
                _requests_mod = None
    return _requests_mod


def _get_firestore_v1_modules() -> tuple[Any, Any, Any]:
    global _firestore_v1_bundle
    if _firestore_v1_bundle is not _SDK_SENTINEL:
        return _firestore_v1_bundle
    with _sdk_import_lock:
        if _firestore_v1_bundle is _SDK_SENTINEL:
            try:
                from google.cloud import firestore_v1 as _firestore_v1
                from google.cloud.firestore_v1.services.firestore import client as _firestore_gapic_client
                from google.cloud.firestore_v1.services.firestore.transports import rest as _firestore_rest
                _firestore_v1_bundle = (_firestore_v1, _firestore_gapic_client, _firestore_rest)
            except Exception:  # pragma: no cover
                _firestore_v1_bundle = (None, None, None)
    return _firestore_v1_bundle

logger = logging.getLogger("laterbox_config_repository")
_FIRESTORE_RPC_TIMEOUT_SEC = 10.0


def compute_config_etag(revision: int, config: ConfigPayload) -> str:
    canonical = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f'"rev-{revision}-{digest}"'


class ConfigRepositoryProtocol(Protocol):
    def get_published(self) -> PublishedConfigRecord: ...
    def get_draft(self) -> DraftConfigRecord: ...
    def save_draft(self, config: ConfigPayload, actor: AdminPrincipal) -> DraftConfigRecord: ...
    def publish_draft(
        self,
        *,
        expected_base_revision: int,
        summary: str,
        actor: AdminPrincipal,
        config: Optional[ConfigPayload] = None,
    ) -> PublishedConfigRecord: ...
    def list_revisions(self, limit: int = 30) -> List[RevisionRecord]: ...
    def get_revision(self, revision: int) -> Optional[RevisionRecord]: ...
    def rollback_to_revision(
        self,
        *,
        target_revision: int,
        expected_current_revision: int,
        summary: str,
        actor: AdminPrincipal,
    ) -> PublishedConfigRecord: ...
    def list_audit_events(self, limit: int = 50) -> List[AuditEventRecord]: ...
    def save_hero_asset(self, asset: ValidatedHeroAsset, actor: AdminPrincipal) -> HeroAssetMetadata: ...
    def get_hero_asset(self, asset_id: str) -> Optional[Dict[str, Any]]: ...


class InMemoryConfigRepository:
    """Thread-safe in-memory repository for unit & integration testing without external network calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        now = utc_now_iso()
        default_cfg = default_config_payload()
        self._published = PublishedConfigRecord(
            schemaVersion=CONFIG_SCHEMA_VERSION,
            revision=0,
            etag=compute_config_etag(0, default_cfg),
            publishedAt=now,
            publishedByUid="system",
            publishedByEmail="system",
            summary="Initial default configuration",
            config=default_cfg,
        )
        self._draft = DraftConfigRecord(
            schemaVersion=CONFIG_SCHEMA_VERSION,
            baseRevision=0,
            updatedAt=now,
            updatedByUid="system",
            updatedByEmail="system",
            validationStatus="valid",
            config=default_cfg.model_copy(deep=True),
        )
        self._revisions: Dict[int, RevisionRecord] = {}
        self._audit: List[AuditEventRecord] = []
        self._hero_assets: Dict[str, Dict[str, Any]] = {}

    def get_published(self) -> PublishedConfigRecord:
        with self._lock:
            return self._published.model_copy(deep=True)

    def get_draft(self) -> DraftConfigRecord:
        with self._lock:
            return self._draft.model_copy(deep=True)

    def save_draft(self, config: ConfigPayload, actor: AdminPrincipal) -> DraftConfigRecord:
        now = utc_now_iso()
        with self._lock:
            diff = compute_config_diff(self._published.config, config)
            self._draft = DraftConfigRecord(
                schemaVersion=CONFIG_SCHEMA_VERSION,
                baseRevision=self._published.revision,
                updatedAt=now,
                updatedByUid=actor.uid,
                updatedByEmail=actor.email,
                validationStatus="valid",
                config=config.model_copy(deep=True),
            )
            self._audit.insert(
                0,
                AuditEventRecord(
                    id=uuid.uuid4().hex,
                    timestamp=now,
                    actorUid=actor.uid,
                    actorEmail=actor.email,
                    action="draft_updated",
                    revision=self._published.revision,
                    summary="Updated draft configuration",
                    diffSummary=diff,
                ),
            )
            return self._draft.model_copy(deep=True)

    def publish_draft(
        self,
        *,
        expected_base_revision: int,
        summary: str,
        actor: AdminPrincipal,
        config: Optional[ConfigPayload] = None,
    ) -> PublishedConfigRecord:
        now = utc_now_iso()
        with self._lock:
            if self._published.revision != expected_base_revision:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "code": "revision_conflict",
                        "message": "Another administrator published newer live settings while you were editing. Reload or reconcile your changes before publishing.",
                        "currentRevision": self._published.revision,
                    },
                )
            next_rev = self._published.revision + 1
            candidate = (
                config.model_copy(deep=True)
                if config is not None
                else self._draft.config.model_copy(deep=True)
            )
            diff = compute_config_diff(self._published.config, candidate)
            self._published = PublishedConfigRecord(
                schemaVersion=CONFIG_SCHEMA_VERSION,
                revision=next_rev,
                etag=compute_config_etag(next_rev, candidate),
                publishedAt=now,
                publishedByUid=actor.uid,
                publishedByEmail=actor.email,
                summary=summary.strip() or f"Published update #{next_rev}",
                rollbackFromRevision=None,
                config=candidate.model_copy(deep=True),
            )
            self._revisions[next_rev] = RevisionRecord(
                schemaVersion=CONFIG_SCHEMA_VERSION,
                revision=next_rev,
                publishedAt=now,
                publishedByUid=actor.uid,
                publishedByEmail=actor.email,
                summary=self._published.summary,
                rollbackFromRevision=None,
                config=candidate.model_copy(deep=True),
            )
            self._draft = DraftConfigRecord(
                schemaVersion=CONFIG_SCHEMA_VERSION,
                baseRevision=next_rev,
                updatedAt=now,
                updatedByUid=actor.uid,
                updatedByEmail=actor.email,
                validationStatus="valid",
                config=candidate.model_copy(deep=True),
            )
            self._audit.insert(
                0,
                AuditEventRecord(
                    id=uuid.uuid4().hex,
                    timestamp=now,
                    actorUid=actor.uid,
                    actorEmail=actor.email,
                    action="publish",
                    revision=next_rev,
                    summary=self._published.summary,
                    diffSummary=diff,
                ),
            )
            return self._published.model_copy(deep=True)

    def list_revisions(self, limit: int = 30) -> List[RevisionRecord]:
        with self._lock:
            ordered = sorted(self._revisions.values(), key=lambda r: r.revision, reverse=True)
            return [r.model_copy(deep=True) for r in ordered[:limit]]

    def get_revision(self, revision: int) -> Optional[RevisionRecord]:
        with self._lock:
            rec = self._revisions.get(revision)
            return rec.model_copy(deep=True) if rec else None

    def rollback_to_revision(
        self,
        *,
        target_revision: int,
        expected_current_revision: int,
        summary: str,
        actor: AdminPrincipal,
    ) -> PublishedConfigRecord:
        now = utc_now_iso()
        with self._lock:
            if self._published.revision != expected_current_revision:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Revision conflict: expected current revision {expected_current_revision}, "
                        f"but published revision is {self._published.revision}."
                    ),
                )
            target = self._revisions.get(target_revision)
            if target is None:
                raise HTTPException(status_code=404, detail=f"Revision {target_revision} was not found.")
            next_rev = self._published.revision + 1
            restored = target.config.model_copy(deep=True)
            diff = compute_config_diff(self._published.config, restored)
            eff_summary = summary.strip() or f"Rolled back to revision {target_revision}"
            self._published = PublishedConfigRecord(
                schemaVersion=CONFIG_SCHEMA_VERSION,
                revision=next_rev,
                etag=compute_config_etag(next_rev, restored),
                publishedAt=now,
                publishedByUid=actor.uid,
                publishedByEmail=actor.email,
                summary=eff_summary,
                rollbackFromRevision=target_revision,
                config=restored.model_copy(deep=True),
            )
            self._revisions[next_rev] = RevisionRecord(
                schemaVersion=CONFIG_SCHEMA_VERSION,
                revision=next_rev,
                publishedAt=now,
                publishedByUid=actor.uid,
                publishedByEmail=actor.email,
                summary=eff_summary,
                rollbackFromRevision=target_revision,
                config=restored.model_copy(deep=True),
            )
            self._draft = DraftConfigRecord(
                schemaVersion=CONFIG_SCHEMA_VERSION,
                baseRevision=next_rev,
                updatedAt=now,
                updatedByUid=actor.uid,
                updatedByEmail=actor.email,
                validationStatus="valid",
                config=restored.model_copy(deep=True),
            )
            self._audit.insert(
                0,
                AuditEventRecord(
                    id=uuid.uuid4().hex,
                    timestamp=now,
                    actorUid=actor.uid,
                    actorEmail=actor.email,
                    action="rollback",
                    revision=next_rev,
                    summary=eff_summary,
                    diffSummary=diff,
                ),
            )
            return self._published.model_copy(deep=True)

    def list_audit_events(self, limit: int = 50) -> List[AuditEventRecord]:
        with self._lock:
            return [a.model_copy(deep=True) for a in self._audit[:limit]]

    def save_hero_asset(self, asset: ValidatedHeroAsset, actor: AdminPrincipal) -> HeroAssetMetadata:
        now = utc_now_iso()
        url = f"/config/v1/assets/{asset.asset_id}"
        with self._lock:
            self._hero_assets[asset.asset_id] = {
                "assetId": asset.asset_id,
                "url": url,
                "contentType": asset.content_type,
                "width": asset.width,
                "height": asset.height,
                "sizeBytes": asset.size_bytes,
                "sha256": asset.sha256,
                "filename": asset.filename,
                "uploadedAt": now,
                "uploadedByUid": actor.uid,
                "uploadedByEmail": actor.email,
                "data": asset.data,
            }
        return HeroAssetMetadata(
            assetId=asset.asset_id,
            url=url,
            contentType=asset.content_type,
            width=asset.width,
            height=asset.height,
            sizeBytes=asset.size_bytes,
            sha256=asset.sha256,
            filename=asset.filename,
            uploadedAt=now,
            uploadedByEmail=actor.email,
        )

    def get_hero_asset(self, asset_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            record = self._hero_assets.get(asset_id)
            return dict(record) if record else None


class FirestoreConfigRepository:
    """
    Production Firestore-backed repository using atomic transactions for publish
    and rollback, immutable historical revision documents, and append-only audit logs.
    """

    def __init__(self, db_client: Optional[Any] = None, prefix: Optional[str] = None) -> None:
        self._db_override = db_client
        self._prefix = (prefix or os.environ.get("LATERBOX_FIRESTORE_COLLECTION_PREFIX", "laterbox")).strip() or "laterbox"
        self._db_lock = threading.Lock()
        self._cached_db: Any = None
        self._cached_db_id: Optional[str] = None

    @staticmethod
    def _configure_rest_transport(client: Any) -> Any:
        mode = os.environ.get("LATERBOX_FIRESTORE_TRANSPORT", "rest").strip().lower()
        if mode == "grpc":
            return client
        firestore_v1, firestore_gapic_client, firestore_rest = _get_firestore_v1_modules()
        if (
            firestore_v1 is None
            or firestore_gapic_client is None
            or firestore_rest is None
            or not isinstance(client, firestore_v1.Client)
        ):
            return client
        try:
            credentials = getattr(client, "_credentials", None)
            target = getattr(client, "_target", None)
            if credentials is None or not target:
                return client
            transport = firestore_rest.FirestoreRestTransport(
                host=target,
                credentials=credentials,
            )
            if hasattr(transport._session, "mount"):
                try:
                    from requests.adapters import HTTPAdapter

                    adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
                    transport._session.mount("https://", adapter)
                    transport._session.mount("http://", adapter)
                except Exception:
                    pass
            orig_request = transport._session.request

            def _bounded_request(method: str, url: str, **kwargs: Any) -> Any:
                req_timeout = kwargs.get("timeout")
                try:
                    numeric_timeout = float(req_timeout) if req_timeout is not None else None
                except (TypeError, ValueError):
                    numeric_timeout = None
                if numeric_timeout is None or numeric_timeout > _FIRESTORE_RPC_TIMEOUT_SEC:
                    kwargs["timeout"] = _FIRESTORE_RPC_TIMEOUT_SEC
                return orig_request(method, url, **kwargs)

            transport._session.request = _bounded_request
            client._transport = transport
            client._firestore_api_internal = firestore_gapic_client.FirestoreClient(
                transport=transport,
                client_options=getattr(client, "_client_options", None),
            )
            wrapped_methods = getattr(transport, "_wrapped_methods", None)
            if isinstance(wrapped_methods, dict):
                max_deadline = _FIRESTORE_RPC_TIMEOUT_SEC + 2.0
                for wrapped in wrapped_methods.values():
                    cur_timeout = getattr(wrapped, "_timeout", None)
                    if isinstance(cur_timeout, (int, float)) and cur_timeout > _FIRESTORE_RPC_TIMEOUT_SEC:
                        wrapped._timeout = _FIRESTORE_RPC_TIMEOUT_SEC
                    retry_obj = getattr(wrapped, "_retry", None)
                    if retry_obj is not None and hasattr(retry_obj, "with_deadline"):
                        cur_deadline = getattr(retry_obj, "_deadline", None)
                        if cur_deadline is None or (isinstance(cur_deadline, (int, float)) and cur_deadline > max_deadline):
                            retry_obj = retry_obj.with_deadline(max_deadline)
                        if hasattr(retry_obj, "with_delay"):
                            cur_max = getattr(retry_obj, "_maximum", None)
                            if isinstance(cur_max, (int, float)) and cur_max > 2.0:
                                retry_obj = retry_obj.with_delay(maximum=2.0)
                        wrapped._retry = retry_obj
        except Exception as exc:
            logger.warning("Falling back to default Firestore transport: %s", type(exc).__name__)
        return client

    def _db(self) -> Any:
        if self._db_override is not None:
            return self._db_override
        fb_firestore = _get_fb_firestore()
        if fb_firestore is None:
            raise HTTPException(status_code=503, detail="Firestore SDK is unavailable.")
        database_id = os.environ.get("LATERBOX_FIRESTORE_DATABASE_ID", "").strip()
        with self._db_lock:
            if self._cached_db is not None and self._cached_db_id == database_id:
                return self._cached_db
            app = get_firebase_app()
            client = (
                fb_firestore.client(app=app, database_id=database_id)
                if database_id
                else fb_firestore.client(app=app)
            )
            client = self._configure_rest_transport(client)
            self._cached_db = client
            self._cached_db_id = database_id
            return client

    def _reset_db_client(self) -> None:
        with self._db_lock:
            self._cached_db = None
            self._cached_db_id = None

    def _translate_firestore_error(self, operation: str, exc: Exception) -> HTTPException:
        if isinstance(exc, HTTPException):
            return exc
        requests_lib = _get_requests_lib()
        api_core_exceptions = _get_api_core_exceptions()
        timeout_types = [TimeoutError]
        if requests_lib is not None:
            timeout_types.append(requests_lib.exceptions.Timeout)
        aborted_types = []
        if api_core_exceptions is not None:
            for attr in ("DeadlineExceeded", "GatewayTimeout"):
                cls = getattr(api_core_exceptions, attr, None)
                if isinstance(cls, type):
                    timeout_types.append(cls)
            aborted_cls = getattr(api_core_exceptions, "Aborted", None)
            if isinstance(aborted_cls, type):
                aborted_types.append(aborted_cls)

        if isinstance(exc, tuple(timeout_types)) or (
            api_core_exceptions is not None
            and isinstance(exc, getattr(api_core_exceptions, "RetryError", ()))
            and any(t for t in timeout_types if isinstance(getattr(exc, "__cause__", None), t))
        ):
            self._reset_db_client()
            logger.warning("Firestore operation %s timed out: %s", operation, type(exc).__name__)
            return HTTPException(
                status_code=504,
                detail={
                    "code": "firestore_timeout",
                    "message": (
                        f"Firestore {operation} timed out before completing. "
                        "No partial changes were committed."
                    ),
                    "operation": operation,
                },
            )

        if (aborted_types and isinstance(exc, tuple(aborted_types))) or (
            isinstance(exc, ValueError) and "transaction" in str(exc).lower()
        ):
            logger.warning("Firestore operation %s conflicted: %s", operation, type(exc).__name__)
            return HTTPException(
                status_code=409,
                detail={
                    "code": "transaction_conflict",
                    "message": (
                        "Firestore transaction conflicted with a concurrent update. "
                        "Please reload and try publishing again."
                    ),
                    "operation": operation,
                },
            )

        rate_limit_types = []
        if api_core_exceptions is not None:
            for attr in ("TooManyRequests", "ResourceExhausted"):
                cls = getattr(api_core_exceptions, attr, None)
                if isinstance(cls, type):
                    rate_limit_types.append(cls)

        if rate_limit_types and isinstance(exc, tuple(rate_limit_types)):
            self._reset_db_client()
            raw_msg = str(exc or "").strip()
            is_quota = "quota" in raw_msg.lower()
            logger.warning("Firestore operation %s hit 429/quota: %s", operation, raw_msg[:180])
            if is_quota:
                is_write_op = operation in ("save_draft", "publish_draft", "rollback_to_revision", "save_hero_asset")
                quota_msg = (
                    "Firebase Firestore daily write quota is exhausted (Quota exceeded). "
                    "Wait for the daily quota reset at midnight PT or upgrade the Firebase plan to Blaze; live configuration was not modified."
                    if is_write_op
                    else "Firebase Firestore daily read quota is exhausted (Quota exceeded). "
                    "Wait for the daily quota reset at midnight PT or upgrade the Firebase plan to Blaze."
                )
                return HTTPException(
                    status_code=503,
                    detail={
                        "code": "firestore_quota_exceeded",
                        "message": quota_msg,
                        "operation": operation,
                        "errorType": type(exc).__name__,
                    },
                )
            return HTTPException(
                status_code=503,
                detail={
                    "code": "firestore_rate_limited",
                    "message": (
                        f"Firestore {operation} was rate-limited ({type(exc).__name__}: {raw_msg[:140] or 'TooManyRequests'}). "
                        "Wait a few seconds and try publishing again; live configuration was not modified."
                    ),
                    "operation": operation,
                    "errorType": type(exc).__name__,
                },
            )

        self._reset_db_client()
        logger.warning("Firestore operation %s failed: %s", operation, type(exc).__name__)
        return HTTPException(
            status_code=503,
            detail={
                "code": "firestore_unavailable",
                "message": (
                    f"Firestore {operation} failed temporarily ({type(exc).__name__}). "
                    "Live configuration was not partially modified."
                ),
                "operation": operation,
                "errorType": type(exc).__name__,
            },
        )

    def _get_with_timeout(self, doc_ref: Any, **kwargs: Any) -> Any:
        try:
            return doc_ref.get(timeout=_FIRESTORE_RPC_TIMEOUT_SEC, **kwargs)
        except TypeError:
            return doc_ref.get(**kwargs)

    def _set_with_timeout(self, doc_ref: Any, data: Dict[str, Any]) -> Any:
        try:
            return doc_ref.set(data, timeout=_FIRESTORE_RPC_TIMEOUT_SEC)
        except TypeError:
            return doc_ref.set(data)

    def _stream_with_timeout(self, query: Any) -> List[Any]:
        try:
            return list(query.stream(timeout=_FIRESTORE_RPC_TIMEOUT_SEC))
        except TypeError:
            return list(query.stream())

    def _config_collection(self, db: Any):
        return db.collection(f"{self._prefix}_config")

    def _revisions_collection(self, db: Any):
        return db.collection(f"{self._prefix}_config_revisions")

    def _audit_collection(self, db: Any):
        return db.collection(f"{self._prefix}_config_audit")

    def _parse_published_doc(self, data: Optional[Dict[str, Any]]) -> PublishedConfigRecord:
        if not data:
            default_cfg = default_config_payload()
            return PublishedConfigRecord(
                schemaVersion=CONFIG_SCHEMA_VERSION,
                revision=0,
                etag=compute_config_etag(0, default_cfg),
                publishedAt=utc_now_iso(),
                publishedByUid="system",
                publishedByEmail="system",
                summary="Initial default configuration",
                config=default_cfg,
            )
        cfg_model, errors = validate_config_payload(data.get("config") or {})
        if cfg_model is None:
            raise HTTPException(status_code=502, detail=f"Stored configuration failed validation: {errors}")
        rev = int(data.get("revision") or 0)
        return PublishedConfigRecord(
            schemaVersion=int(data.get("schemaVersion") or CONFIG_SCHEMA_VERSION),
            revision=rev,
            etag=str(data.get("etag") or compute_config_etag(rev, cfg_model)),
            publishedAt=str(data.get("publishedAt") or utc_now_iso()),
            publishedByUid=str(data.get("publishedByUid") or "system"),
            publishedByEmail=str(data.get("publishedByEmail") or "system"),
            summary=str(data.get("summary") or ""),
            rollbackFromRevision=data.get("rollbackFromRevision"),
            config=cfg_model,
        )

    def get_published(self) -> PublishedConfigRecord:
        try:
            db = self._db()
            snap = self._get_with_timeout(self._config_collection(db).document("published"))
            return self._parse_published_doc(snap.to_dict() if snap.exists else None)
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            raise self._translate_firestore_error("get_published", exc) from exc

    def get_draft(self) -> DraftConfigRecord:
        try:
            db = self._db()
            snap = self._get_with_timeout(self._config_collection(db).document("draft"))
            if not snap.exists:
                published = self.get_published()
                return DraftConfigRecord(
                    schemaVersion=CONFIG_SCHEMA_VERSION,
                    baseRevision=published.revision,
                    updatedAt=published.publishedAt,
                    updatedByUid=published.publishedByUid,
                    updatedByEmail=published.publishedByEmail,
                    validationStatus="valid",
                    config=published.config,
                )
            data = snap.to_dict() or {}
            cfg_model, errors = validate_config_payload(data.get("config") or {})
            if cfg_model is None:
                raise HTTPException(status_code=502, detail=f"Stored draft failed validation: {errors}")
            return DraftConfigRecord(
                schemaVersion=int(data.get("schemaVersion") or CONFIG_SCHEMA_VERSION),
                baseRevision=int(data.get("baseRevision") or 0),
                updatedAt=str(data.get("updatedAt") or utc_now_iso()),
                updatedByUid=str(data.get("updatedByUid") or "system"),
                updatedByEmail=str(data.get("updatedByEmail") or "system"),
                validationStatus=str(data.get("validationStatus") or "valid"),
                config=cfg_model,
            )
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            raise self._translate_firestore_error("get_draft", exc) from exc

    def save_draft(self, config: ConfigPayload, actor: AdminPrincipal) -> DraftConfigRecord:
        try:
            db = self._db()
            now = utc_now_iso()
            published = self.get_published()
            diff = compute_config_diff(published.config, config)
            record = DraftConfigRecord(
                schemaVersion=CONFIG_SCHEMA_VERSION,
                baseRevision=published.revision,
                updatedAt=now,
                updatedByUid=actor.uid,
                updatedByEmail=actor.email,
                validationStatus="valid",
                config=config,
            )
            audit = AuditEventRecord(
                id=uuid.uuid4().hex,
                timestamp=now,
                actorUid=actor.uid,
                actorEmail=actor.email,
                action="draft_updated",
                revision=published.revision,
                summary="Updated draft configuration",
                diffSummary=diff,
            )
            draft_ref = self._config_collection(db).document("draft")
            audit_ref = self._audit_collection(db).document(audit.id)
            if hasattr(db, "batch"):
                batch = db.batch()
                batch.set(draft_ref, record.model_dump(mode="json"))
                batch.set(audit_ref, audit.model_dump(mode="json"))
                try:
                    batch.commit(timeout=_FIRESTORE_RPC_TIMEOUT_SEC)
                except TypeError:
                    batch.commit()
            else:
                self._set_with_timeout(draft_ref, record.model_dump(mode="json"))
                self._set_with_timeout(audit_ref, audit.model_dump(mode="json"))
            return record
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            raise self._translate_firestore_error("save_draft", exc) from exc

    def _run_transaction(self, db: Any, fn, *, operation: str = "transaction"):
        try:
            fb_firestore = _get_fb_firestore()
            if fb_firestore is not None and hasattr(db, "transaction"):
                try:
                    tx = db.transaction(max_attempts=2)
                except TypeError:
                    tx = db.transaction()
                return fb_firestore.transactional(fn)(tx)
            return fn(db.transaction())
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            raise self._translate_firestore_error(operation, exc) from exc

    def publish_draft(
        self,
        *,
        expected_base_revision: int,
        summary: str,
        actor: AdminPrincipal,
        config: Optional[ConfigPayload] = None,
    ) -> PublishedConfigRecord:
        try:
            db = self._db()
            pub_ref = self._config_collection(db).document("published")
            draft_ref = self._config_collection(db).document("draft")
            now = utc_now_iso()

            def _tx_publish(transaction: Any) -> PublishedConfigRecord:
                pub_snap = self._get_with_timeout(pub_ref, transaction=transaction)
                current_pub = self._parse_published_doc(pub_snap.to_dict() if pub_snap.exists else None)
                if current_pub.revision != expected_base_revision:
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "code": "revision_conflict",
                            "message": "Another administrator published newer live settings while you were editing. Reload or reconcile your changes before publishing.",
                            "currentRevision": current_pub.revision,
                        },
                    )
                if config is not None:
                    candidate = config.model_copy(deep=True)
                else:
                    draft_snap = self._get_with_timeout(draft_ref, transaction=transaction)
                    if draft_snap.exists:
                        draft_data = draft_snap.to_dict() or {}
                        parsed_cfg, errors = validate_config_payload(draft_data.get("config") or {})
                        if parsed_cfg is None:
                            raise HTTPException(status_code=400, detail={"errors": errors})
                        candidate = parsed_cfg
                    else:
                        candidate = current_pub.config

                next_rev = current_pub.revision + 1
                eff_summary = summary.strip() or f"Published update #{next_rev}"
                diff = compute_config_diff(current_pub.config, candidate)
                new_pub = PublishedConfigRecord(
                    schemaVersion=CONFIG_SCHEMA_VERSION,
                    revision=next_rev,
                    etag=compute_config_etag(next_rev, candidate),
                    publishedAt=now,
                    publishedByUid=actor.uid,
                    publishedByEmail=actor.email,
                    summary=eff_summary,
                    rollbackFromRevision=None,
                    config=candidate,
                )
                rev_rec = RevisionRecord(
                    schemaVersion=CONFIG_SCHEMA_VERSION,
                    revision=next_rev,
                    publishedAt=now,
                    publishedByUid=actor.uid,
                    publishedByEmail=actor.email,
                    summary=eff_summary,
                    rollbackFromRevision=None,
                    config=candidate,
                )
                new_draft = DraftConfigRecord(
                    schemaVersion=CONFIG_SCHEMA_VERSION,
                    baseRevision=next_rev,
                    updatedAt=now,
                    updatedByUid=actor.uid,
                    updatedByEmail=actor.email,
                    validationStatus="valid",
                    config=candidate,
                )
                audit = AuditEventRecord(
                    id=f"publish-{next_rev}",
                    timestamp=now,
                    actorUid=actor.uid,
                    actorEmail=actor.email,
                    action="publish",
                    revision=next_rev,
                    summary=eff_summary,
                    diffSummary=diff,
                )
                rev_ref = self._revisions_collection(db).document(str(next_rev))
                audit_ref = self._audit_collection(db).document(audit.id)
                transaction.set(pub_ref, new_pub.model_dump(mode="json"))
                transaction.set(rev_ref, rev_rec.model_dump(mode="json"))
                transaction.set(draft_ref, new_draft.model_dump(mode="json"))
                transaction.set(audit_ref, audit.model_dump(mode="json"))
                return new_pub

            return self._run_transaction(db, _tx_publish, operation="publish_draft")
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            raise self._translate_firestore_error("publish_draft", exc) from exc

    def list_revisions(self, limit: int = 30) -> List[RevisionRecord]:
        try:
            db = self._db()
            query = self._revisions_collection(db).order_by("revision", direction="DESCENDING").limit(limit)
            out: List[RevisionRecord] = []
            for snap in self._stream_with_timeout(query):
                data = snap.to_dict() or {}
                cfg, rev_errors = validate_config_payload(data.get("config") or {})
                if cfg is None:
                    logger.warning(
                        "Skipping invalid historical revision %s in list_revisions: %s",
                        data.get("revision") or getattr(snap, "id", "?"),
                        rev_errors[:3],
                    )
                    continue
                out.append(
                    RevisionRecord(
                        schemaVersion=int(data.get("schemaVersion") or CONFIG_SCHEMA_VERSION),
                        revision=int(data.get("revision") or 0),
                        publishedAt=str(data.get("publishedAt") or ""),
                        publishedByUid=str(data.get("publishedByUid") or ""),
                        publishedByEmail=str(data.get("publishedByEmail") or ""),
                        summary=str(data.get("summary") or ""),
                        rollbackFromRevision=data.get("rollbackFromRevision"),
                        config=cfg,
                    )
                )
            return out
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            raise self._translate_firestore_error("list_revisions", exc) from exc

    def get_revision(self, revision: int) -> Optional[RevisionRecord]:
        try:
            db = self._db()
            snap = self._get_with_timeout(self._revisions_collection(db).document(str(revision)))
            if not snap.exists:
                return None
            data = snap.to_dict() or {}
            cfg, errors = validate_config_payload(data.get("config") or {})
            if cfg is None:
                raise HTTPException(status_code=502, detail=f"Stored revision {revision} invalid: {errors}")
            return RevisionRecord(
                schemaVersion=int(data.get("schemaVersion") or CONFIG_SCHEMA_VERSION),
                revision=int(data.get("revision") or revision),
                publishedAt=str(data.get("publishedAt") or ""),
                publishedByUid=str(data.get("publishedByUid") or ""),
                publishedByEmail=str(data.get("publishedByEmail") or ""),
                summary=str(data.get("summary") or ""),
                rollbackFromRevision=data.get("rollbackFromRevision"),
                config=cfg,
            )
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            raise self._translate_firestore_error("get_revision", exc) from exc

    def rollback_to_revision(
        self,
        *,
        target_revision: int,
        expected_current_revision: int,
        summary: str,
        actor: AdminPrincipal,
    ) -> PublishedConfigRecord:
        try:
            db = self._db()
            pub_ref = self._config_collection(db).document("published")
            draft_ref = self._config_collection(db).document("draft")
            target_ref = self._revisions_collection(db).document(str(target_revision))
            now = utc_now_iso()

            def _tx_rollback(transaction: Any) -> PublishedConfigRecord:
                pub_snap = self._get_with_timeout(pub_ref, transaction=transaction)
                current_pub = self._parse_published_doc(pub_snap.to_dict() if pub_snap.exists else None)
                if current_pub.revision != expected_current_revision:
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            f"Revision conflict: expected current revision {expected_current_revision}, "
                            f"but published revision is {current_pub.revision}."
                        ),
                    )
                target_snap = self._get_with_timeout(target_ref, transaction=transaction)
                if not target_snap.exists:
                    raise HTTPException(status_code=404, detail=f"Revision {target_revision} was not found.")
                target_data = target_snap.to_dict() or {}
                restored_cfg, errors = validate_config_payload(target_data.get("config") or {})
                if restored_cfg is None:
                    raise HTTPException(status_code=502, detail=f"Historical revision invalid: {errors}")

                next_rev = current_pub.revision + 1
                eff_summary = summary.strip() or f"Rolled back to revision {target_revision}"
                diff = compute_config_diff(current_pub.config, restored_cfg)
                new_pub = PublishedConfigRecord(
                    schemaVersion=CONFIG_SCHEMA_VERSION,
                    revision=next_rev,
                    etag=compute_config_etag(next_rev, restored_cfg),
                    publishedAt=now,
                    publishedByUid=actor.uid,
                    publishedByEmail=actor.email,
                    summary=eff_summary,
                    rollbackFromRevision=target_revision,
                    config=restored_cfg,
                )
                rev_rec = RevisionRecord(
                    schemaVersion=CONFIG_SCHEMA_VERSION,
                    revision=next_rev,
                    publishedAt=now,
                    publishedByUid=actor.uid,
                    publishedByEmail=actor.email,
                    summary=eff_summary,
                    rollbackFromRevision=target_revision,
                    config=restored_cfg,
                )
                new_draft = DraftConfigRecord(
                    schemaVersion=CONFIG_SCHEMA_VERSION,
                    baseRevision=next_rev,
                    updatedAt=now,
                    updatedByUid=actor.uid,
                    updatedByEmail=actor.email,
                    validationStatus="valid",
                    config=restored_cfg,
                )
                audit = AuditEventRecord(
                    id=f"rollback-{next_rev}",
                    timestamp=now,
                    actorUid=actor.uid,
                    actorEmail=actor.email,
                    action="rollback",
                    revision=next_rev,
                    summary=eff_summary,
                    diffSummary=diff,
                )
                rev_ref = self._revisions_collection(db).document(str(next_rev))
                audit_ref = self._audit_collection(db).document(audit.id)
                transaction.set(pub_ref, new_pub.model_dump(mode="json"))
                transaction.set(rev_ref, rev_rec.model_dump(mode="json"))
                transaction.set(draft_ref, new_draft.model_dump(mode="json"))
                transaction.set(audit_ref, audit.model_dump(mode="json"))
                return new_pub

            return self._run_transaction(db, _tx_rollback, operation="rollback_to_revision")
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            raise self._translate_firestore_error("rollback_to_revision", exc) from exc

    def list_audit_events(self, limit: int = 50) -> List[AuditEventRecord]:
        try:
            db = self._db()
            query = self._audit_collection(db).order_by("timestamp", direction="DESCENDING").limit(limit)
            out: List[AuditEventRecord] = []
            for snap in self._stream_with_timeout(query):
                data = snap.to_dict() or {}
                out.append(
                    AuditEventRecord(
                        id=str(data.get("id") or snap.id),
                        timestamp=str(data.get("timestamp") or ""),
                        actorUid=str(data.get("actorUid") or ""),
                        actorEmail=str(data.get("actorEmail") or ""),
                        action=str(data.get("action") or ""),
                        revision=data.get("revision"),
                        summary=str(data.get("summary") or ""),
                        diffSummary=list(data.get("diffSummary") or []),
                    )
                )
            return out
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            raise self._translate_firestore_error("list_audit_events", exc) from exc

    def _hero_assets_collection(self, db: Any):
        return db.collection(f"{self._prefix}_hero_assets")

    def save_hero_asset(self, asset: ValidatedHeroAsset, actor: AdminPrincipal) -> HeroAssetMetadata:
        try:
            db = self._db()
            now = utc_now_iso()
            url = f"/config/v1/assets/{asset.asset_id}"
            doc = {
                "assetId": asset.asset_id,
                "url": url,
                "contentType": asset.content_type,
                "width": asset.width,
                "height": asset.height,
                "sizeBytes": asset.size_bytes,
                "sha256": asset.sha256,
                "filename": asset.filename,
                "uploadedAt": now,
                "uploadedByUid": actor.uid,
                "uploadedByEmail": actor.email,
                "dataB64": base64.b64encode(asset.data).decode("ascii"),
            }
            self._set_with_timeout(self._hero_assets_collection(db).document(asset.asset_id), doc)
            return HeroAssetMetadata(
                assetId=asset.asset_id,
                url=url,
                contentType=asset.content_type,
                width=asset.width,
                height=asset.height,
                sizeBytes=asset.size_bytes,
                sha256=asset.sha256,
                filename=asset.filename,
                uploadedAt=now,
                uploadedByEmail=actor.email,
            )
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            raise self._translate_firestore_error("save_hero_asset", exc) from exc

    def get_hero_asset(self, asset_id: str) -> Optional[Dict[str, Any]]:
        try:
            db = self._db()
            snap = self._get_with_timeout(self._hero_assets_collection(db).document(asset_id))
            if not snap.exists:
                return None
            data = snap.to_dict() or {}
            b64 = data.get("dataB64") or ""
            try:
                raw = base64.b64decode(b64)
            except Exception:
                return None
            return {
                "assetId": str(data.get("assetId") or asset_id),
                "url": str(data.get("url") or f"/config/v1/assets/{asset_id}"),
                "contentType": str(data.get("contentType") or "application/octet-stream"),
                "width": int(data.get("width") or 0),
                "height": int(data.get("height") or 0),
                "sizeBytes": int(data.get("sizeBytes") or len(raw)),
                "sha256": str(data.get("sha256") or ""),
                "filename": str(data.get("filename") or ""),
                "uploadedAt": str(data.get("uploadedAt") or ""),
                "data": raw,
            }
        except Exception as exc:
            if isinstance(exc, HTTPException):
                raise
            raise self._translate_firestore_error("get_hero_asset", exc) from exc
