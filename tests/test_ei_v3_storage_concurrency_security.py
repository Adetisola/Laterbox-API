"""Regression tests for EI 3.0 Checkpoint 2:
- Scalable per-title Firestore catalog docs & idempotent legacy shard migration
- Canonical ID upgrade without duplicates
- Cold-start index & operational stats loading
- Separate profile/snapshot TTL caches & cumulative feedback metrics
- Gateway decide() fallbackModels & complete eiV3Policy snapshot
- Guest Firebase token access to /ei/v3/*, cron/admin maintenance exemption, and v3 guest linking
- Embedding validation preserving prior valid vectors on dimension mismatch/failure
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional

from fastapi.testclient import TestClient

import api
import security
from config import auth as config_auth
from config.models import AdminPrincipal
from ei import v3_catalog
from ei.repository import InMemoryEiRepository, set_ei_repository_for_testing
from ei.v3_models import (
    CatalogRecordV3,
    CatalogShardV3,
    ConsentUpdateRequestV3,
    EiV3Event,
    FeedbackEventV3,
    HomepageCompositionV3,
)
from ei.v3_repository import EiV3Repository, reset_ei_v3_repository_for_testing
from gateway import GatewayRuntimeConfig, ModelGateway, reset_model_gateway_for_testing
from gateway.models import (
    DecisionQuestionScore,
    GatewayError,
    GatewayErrorKind,
    GatewayRequestOptions,
    TaskRouteConfig,
)
from tests.test_model_gateway import _MockAdapter


class _MemSnap:
    def __init__(self, doc_id: str, data: Optional[Dict[str, Any]], ref: Any) -> None:
        self.id = doc_id
        self._data = dict(data) if data is not None else None
        self.exists = data is not None
        self.reference = ref

    def to_dict(self) -> Optional[Dict[str, Any]]:
        return dict(self._data) if self._data is not None else None


class _MemDocRef:
    def __init__(self, store: Dict[str, Dict[str, Any]], path: str, doc_id: str) -> None:
        self._store = store
        self._path = path
        self.id = doc_id

    def collection(self, name: str) -> "_MemCollectionRef":
        return _MemCollectionRef(self._store, f"{self._path}/{name}")

    def get(self, transaction: Any = None) -> _MemSnap:
        return _MemSnap(self.id, self._store.get(self._path), self)

    def set(self, data: Dict[str, Any], merge: bool = False) -> None:
        if merge and isinstance(self._store.get(self._path), dict):
            merged = dict(self._store[self._path])
            merged.update(data)
            self._store[self._path] = merged
        else:
            self._store[self._path] = dict(data)

    def delete(self) -> None:
        self._store.pop(self._path, None)


class _MemQuery:
    def __init__(self, store: Dict[str, Dict[str, Any]], prefix: str, limit_n: Optional[int] = None) -> None:
        self._store = store
        self._prefix = prefix
        self._limit_n = limit_n

    def order_by(self, *args, **kwargs):
        return self

    def limit(self, n: int):
        return _MemQuery(self._store, self._prefix, n)

    def stream(self):
        out = []
        pfx = f"{self._prefix}/"
        for k, v in list(self._store.items()):
            if k.startswith(pfx) and "/" not in k[len(pfx) :]:
                doc_id = k[len(pfx) :]
                out.append(_MemSnap(doc_id, v, _MemDocRef(self._store, k, doc_id)))
        return out[: self._limit_n] if self._limit_n is not None else out


class _MemCollectionRef:
    def __init__(self, store: Dict[str, Dict[str, Any]], path: str) -> None:
        self._store = store
        self._path = path

    def document(self, doc_id: str) -> _MemDocRef:
        return _MemDocRef(self._store, f"{self._path}/{doc_id}", doc_id)

    def order_by(self, *args, **kwargs):
        return _MemQuery(self._store, self._path)

    def stream(self):
        return _MemQuery(self._store, self._path).stream()


class _MemBatch:
    def __init__(self) -> None:
        self._ops: List[Any] = []

    def set(self, ref: _MemDocRef, data: Dict[str, Any], merge: bool = False) -> None:
        self._ops.append(("set", ref, data, merge))

    def delete(self, ref: _MemDocRef) -> None:
        self._ops.append(("del", ref))

    def commit(self) -> None:
        for op in self._ops:
            if op[0] == "set":
                op[1].set(op[2], merge=op[3])
            else:
                op[1].delete()


class _MemFirestore:
    def __init__(self) -> None:
        self.docs: Dict[str, Dict[str, Any]] = {}

    def collection(self, name: str) -> _MemCollectionRef:
        return _MemCollectionRef(self.docs, name)

    def get_all(self, refs: List[_MemDocRef]):
        return [r.get() for r in refs]

    def batch(self) -> _MemBatch:
        return _MemBatch()


def test_per_title_storage_legacy_migration_canonical_upgrade_and_cold_start_stats():
    db = _MemFirestore()
    repo = EiV3Repository(prefix="test", db_override=db)

    # Seed legacy monolithic shard_00 directly in Firestore
    legacy_rec = v3_catalog.normalize_subject_to_catalog_record(
        {"subject_id": "leg_1", "title": "Legacy Movie", "subject_type": 1, "genres": ["Drama"]}
    )
    assert legacy_rec is not None
    sid0 = "shard_00"
    db.collection("test_ei_v3_catalog").document(sid0).set(
        CatalogShardV3(shardId=sid0, records={legacy_rec.canonicalId: legacy_rec}).model_dump(mode="json")
    )

    mig = repo.migrate_legacy_catalog_shards()
    assert mig["migratedShards"] == 1
    assert mig["migratedRecords"] == 1
    # Manifest records map should now be empty while per-title subcollection holds the record
    manifest = db.collection("test_ei_v3_catalog").document(sid0).get().to_dict()
    assert manifest is not None
    assert manifest["migratedToPerRecordDocs"] is True
    assert manifest["records"] == {}

    # Upsert moviebox item initially without IMDB ID, then upgrade when IMDB ID arrives
    r_weak = v3_catalog.normalize_subject_to_catalog_record(
        {"subject_id": "up_9", "title": "Upgrade Film", "subject_type": 1, "genres": ["Sci-Fi"]}
    )
    r_strong = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "up_9",
            "title": "Upgrade Film",
            "subject_type": 1,
            "imdb_id": "tt7654321",
            "release_date": "2022-05-01",
            "genres": ["Sci-Fi"],
        }
    )
    assert r_weak and r_strong
    repo.upsert_catalog_records([r_weak])
    repo.upsert_catalog_records([r_strong])

    # Cold-start new repository instance reads per-title docs & stats automatically
    cold_repo = EiV3Repository(prefix="test", db_override=db)
    stats = cold_repo.get_catalog_index_stats()
    assert stats.totalRecords == 2
    assert stats.perRecordStorageActive is True
    assert cold_repo.resolve_canonical_id("moviebox:up_9") == "imdb:tt7654321"
    assert cold_repo.resolve_canonical_id("imdb:tt7654321") == "imdb:tt7654321"

    page, total, next_off = cold_repo.list_catalog_records_paginated(limit=1, offset=0)
    assert len(page) == 1 and total == 2 and next_off == 1


def test_separate_snapshot_profile_ttl_and_cumulative_metrics_across_cold_restart():
    db = _MemFirestore()
    repo = EiV3Repository(prefix="ttltest", db_override=db)
    scope = "acct:u1"

    repo.save_snapshot(scope, HomepageCompositionV3(snapshotId="s1", scopeKey=scope))
    # Snapshot cache hit should NOT mark missing profile cache as fresh
    assert scope in repo._snapshot_cache_exp
    assert scope not in repo._user_cache_exp

    repo.set_consent(scope, ConsentUpdateRequestV3(cloudPersonalizationConsent=True, consentSource="test"))
    now = int(time.time() * 1000)
    repo.ingest_feedback(
        scope,
        [
            FeedbackEventV3(
                feedbackId="fb001",
                recommendationId="rec1",
                mediaKey="moviebox:1",
                action="impression",
                genres=["Drama"],
                createdAtMs=now,
            )
        ],
    )
    # Simulate cold start with fresh EiV3Repository (empty in-memory feedback bucket)
    cold = EiV3Repository(prefix="ttltest", db_override=db)
    _, _, metrics = cold.ingest_feedback(
        scope,
        [
            FeedbackEventV3(
                feedbackId="fb002",
                recommendationId="rec2",
                mediaKey="moviebox:2",
                action="open",
                genres=["Thriller"],
                createdAtMs=now + 100,
            )
        ],
    )
    assert metrics.impressions == 1
    assert metrics.opens == 1
    assert metrics.uniqueRecommendedCount == 2


def test_gateway_decide_uses_fallback_models_and_metrics_expose_full_ei_v3_policy():
    adapter = _MockAdapter()
    models_called: List[str] = []

    async def decide_handler(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        models_called.append(model)
        if model == "gemini-decision-1":
            raise GatewayError(GatewayErrorKind.RATE_LIMITED, "429", retryable=True, model=model)
        return {
            "answers": {
                "fit": {
                    "type": "score",
                    "score": 3.0,
                    "probabilities": {"0": 0.0, "1": 0.0, "2": 0.0, "3": 1.0, "4": 0.0},
                    "confidence": 0.99,
                }
            },
            "usage": {"promptTokenCount": 10, "candidatesTokenCount": 5},
        }

    adapter.decide_handler = decide_handler
    pol = GatewayRuntimeConfig(
        maxRetriesPerModel=0,
        taskRoutes={
            "decision_validation": TaskRouteConfig(
                primaryModel="gemini-decision-1",
                fallbackModels=["gemini-3.5-flash-lite"],
            )
        },
    )
    gw = ModelGateway(adapter=adapter, policy_loader=lambda: pol)
    res = asyncio.run(
        gw.decide(
            options=GatewayRequestOptions(task="decision_validation"),
            shared_input="{}",
            questions={"fit": DecisionQuestionScore(instructions="Rate fit", criteria=["0", "1", "2", "3", "4"])},
        )
    )
    assert models_called == ["gemini-decision-1", "gemini-3.5-flash-lite"]
    assert res.model == "gemini-3.5-flash-lite"

    snap = gw.get_metrics_snapshot()
    assert snap["eiV3Policy"]["catalogSweepPagesPerInvocation"] == pol.catalogSweepPagesPerInvocation
    assert snap["eiV3Policy"]["streamVerificationCronBudget"] == pol.streamVerificationCronBudget
    assert snap["eiV3Policy"]["catalogProviders"]["moviebox"]["enabled"] is True


def test_guest_ei_v3_routes_maintenance_exemption_and_v3_guest_linking(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "0")
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "1234567890")
    monkeypatch.setenv("MOVIEBOX_ALLOW_GUEST_FIREBASE_AUTH", "1")
    monkeypatch.setenv("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", "false")
    monkeypatch.setenv("CRON_SECRET", "cron-super-secret")
    set_ei_repository_for_testing(InMemoryEiRepository())
    repo_v3 = reset_ei_v3_repository_for_testing(EiV3Repository())
    reset_model_gateway_for_testing(ModelGateway(adapter=_MockAdapter()))

    # Guest token verification mocked cleanly
    monkeypatch.setattr(
        security,
        "verify_firebase_guest_id_token",
        lambda tok: {"uid": "guest_abc", "sub": "guest_abc", "firebase": {"sign_in_provider": "anonymous"}},
    )
    monkeypatch.setattr(
        security,
        "verify_firebase_user_id_token",
        lambda tok: {"uid": "acct_real", "sub": "acct_real", "firebase": {"sign_in_provider": "google.com"}},
    )

    assert ("POST", "/ei/v3/ingest") in security.GUEST_ALLOWED_ROUTES
    assert ("POST", "/ei/v3/compose") in security.GUEST_ALLOWED_ROUTES
    assert ("POST", "/ei/v3/admin/catalog/sync") not in security.GUEST_ALLOWED_ROUTES

    client = TestClient(api.app)
    guest_headers = {"X-Firebase-Auth": "fake-guest-jwt"}
    opt_in_res = client.post(
        "/ei/v3/consent",
        headers=guest_headers,
        json={"cloudPersonalizationConsent": True, "consentSource": "test_opt_in"},
    )
    assert opt_in_res.status_code == 200
    r_ingest = client.post(
        "/ei/v3/ingest",
        headers=guest_headers,
        json={
            "events": [
                {
                    "eventId": "g-ev-1",
                    "signalType": "WATCH_COMPLETED",
                    "surfaceScope": "MOVIES",
                    "targetKey": "moviebox:77",
                    "topics": ["Sci-Fi"],
                    "createdAtMs": int(time.time() * 1000),
                }
            ]
        },
    )
    assert r_ingest.status_code == 200
    assert r_ingest.json()["acceptedCount"] == 1

    # Admin sync route blocked for guest Firebase token
    r_admin = client.post("/ei/v3/admin/catalog/sync", headers=guest_headers, json={})
    assert r_admin.status_code in (401, 403)

    # Linking guest moves v3 events & clears guest trace
    link_res = client.post(
        "/ei/v2/sync/link-guest",
        headers={"X-Laterbox-User-Token": "acct-jwt", "X-Laterbox-Guest-Token": "fake-guest-jwt"},
        json={},
    )
    assert link_res.status_code == 200
    body = link_res.json()
    assert body["v3Linked"]["movedEvents"] == 1
    assert len(repo_v3.list_recent_events(body["accountScopeKey"])) == 1
    assert len(repo_v3.list_recent_events(body["guestScopeKey"])) == 0

    # Cron & admin exemptions check cleanly (and reject invalid bearer)
    assert "/ei/v3/internal/cron" in api._MAINTENANCE_EXEMPT_EXACT
    assert "/ei/v3/admin" in api._MAINTENANCE_EXEMPT_PREFIXES
    bad_cron = client.post("/ei/v3/internal/cron", headers={"Authorization": "Bearer wrong"})
    assert bad_cron.status_code == 403


def test_embedding_dimension_mismatch_preserves_prior_vector(monkeypatch):
    monkeypatch.setenv("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", "false")
    set_ei_repository_for_testing(InMemoryEiRepository())
    repo = reset_ei_v3_repository_for_testing(EiV3Repository())
    adapter = _MockAdapter()
    adapter.embed_handler = lambda m, p: {"embedding": {"values": [0.1, 0.2, 0.3]}}  # wrong dims (< 256)
    gw = reset_model_gateway_for_testing(
        ModelGateway(adapter=adapter, policy_loader=lambda: GatewayRuntimeConfig())
    )
    _ = gw

    prior_vec = [0.05] * 256
    rec = v3_catalog.normalize_subject_to_catalog_record(
        {"subject_id": "emb_guard_1", "title": "Protected Vector", "subject_type": 1, "genres": ["Drama"]}
    )
    assert rec is not None
    rec.embedding256 = list(prior_vec)
    rec.embeddingSourceMetadataVersion = "stale_ver"
    repo.upsert_catalog_records([rec])

    updated = asyncio.run(v3_catalog.backfill_catalog_embeddings(max_items=2))
    assert updated == 0
    kept = repo.resolve_catalog_record("moviebox:emb_guard_1")
    assert kept is not None
    assert kept.embedding256 == prior_vec
