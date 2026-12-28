"""Tests for Phase 1B EI v2/v3 retention upgrades:
- Strict cloudPersonalizationConsent=False default for new users (preserving stored docs)
- EI v2 route consent enforcement + backup sync allowed with localProfileSnapshot stripped
- movie_watch_cycle monotonic union merge + movie_watch_history verifiedRewatchCount max() merge
- Exact storageBackend reporting ("sqlite" / "firestore" / "in_memory")
- Next Best Watch + Tonight's 3 + Backups in single compose pass with grounded reason validation
- Server-side SWR non-blocking background refresh
- Cycle-scoped semantic deduplication + legacy unverified rewatch exclusion + metadata alias matching
- Feedback legacy action normalization, immediate profile mutation, snapshot pruning, undo, and durable rollups
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict

from fastapi.testclient import TestClient
import pytest

pytestmark = pytest.mark.usefixtures("passive_index_enabled")

import api
from config import auth as config_auth
from config.models import AdminPrincipal
from ei import v3_catalog, v3_composer, v3_understanding
from ei.models import CloudUserProfile, SyncEntityEnvelope
from ei.repository import FirestoreEiRepository, InMemoryEiRepository, set_ei_repository_for_testing
from ei.v3_models import (
    CatalogRecordV3,
    ConsentStateV3,
    ConsentUpdateRequestV3,
    EiV3Event,
    FeedbackEventV3,
    HomepageCompositionV3,
    HomepageRailItemV3,
    HomepageRailV3,
    MAX_PROCESSED_EVENT_IDS,
    NextBestWatchDecisionV3,
    TonightsPickV3,
    UserUnderstandingProfileV3,
)
from ei.v3_repository import EiV3Repository, reset_ei_v3_repository_for_testing
from gateway import ModelGateway, reset_model_gateway_for_testing
from tests.test_ei_v3_storage_concurrency_security import _MemFirestore
from tests.test_model_gateway import _MockAdapter


def _setup_env(monkeypatch, *, adapter=None, db=None):
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "1")
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-api-key")
    monkeypatch.setenv("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", "false")
    repo_v2 = FirestoreEiRepository(db_override=db) if db is not None else InMemoryEiRepository()
    set_ei_repository_for_testing(repo_v2)
    repo_v3 = reset_ei_v3_repository_for_testing(EiV3Repository(prefix="ret", db_override=db))
    v3_composer._NON_PERS_CACHE.clear()
    gw = reset_model_gateway_for_testing(ModelGateway(adapter=adapter or _MockAdapter()))
    headers = {"X-API-Key": "test-api-key", "X-Laterbox-Install-Id": "inst-retention-1"}
    return repo_v2, repo_v3, gw, headers


def test_permanent_consent_default_and_legacy_doc_normalization():
    db = _MemFirestore()
    repo = EiV3Repository(prefix="cdef", db_override=db)

    # Brand new unset scope resolves cloudPersonalizationConsent=True and assistantPersonalContextEnabled=True
    fresh = repo.get_consent("inst:brand_new")
    assert fresh.cloudPersonalizationConsent is True
    assert fresh.assistantPersonalContextEnabled is True
    assert fresh.consentExplicitlySet is False
    assert ConsentStateV3().cloudPersonalizationConsent is True
    assert ConsentStateV3().assistantPersonalContextEnabled is True

    # Existing stored doc with consent=True is preserved across cold restarts
    db.collection("cdef_ei_v3_users").document("inst:existing_yes").set(
        {
            "scopeKey": "inst:existing_yes",
            "consent": {
                "scopeKey": "inst:existing_yes",
                "cloudPersonalizationConsent": True,
                "consentExplicitlySet": True,
                "consentUpdatedAtMs": 12345,
                "consentSource": "legacy_migration",
            },
        }
    )
    cold = EiV3Repository(prefix="cdef", db_override=db)
    preserved = cold.get_consent("inst:existing_yes")
    assert preserved.cloudPersonalizationConsent is True
    assert preserved.consentExplicitlySet is True
    assert preserved.consentUpdatedAtMs == 12345
    assert preserved.consentSource == "legacy_migration"
    assert preserved.assistantPersonalContextEnabled is True

    # Legacy stored doc with cloudPersonalizationConsent=False normalizes to True
    # while preserving consent metadata and assistantPersonalContextEnabled=False
    db.collection("cdef_ei_v3_users").document("inst:legacy_no").set(
        {
            "scopeKey": "inst:legacy_no",
            "consent": {
                "scopeKey": "inst:legacy_no",
                "cloudPersonalizationConsent": False,
                "consentExplicitlySet": True,
                "consentUpdatedAtMs": 67890,
                "consentSource": "legacy_opt_out",
                "assistantPersonalContextEnabled": False,
            },
        }
    )
    cold_legacy = EiV3Repository(prefix="cdef", db_override=db)
    migrated = cold_legacy.get_consent("inst:legacy_no")
    assert migrated.cloudPersonalizationConsent is True
    assert migrated.consentExplicitlySet is True
    assert migrated.consentUpdatedAtMs == 67890
    assert migrated.consentSource == "legacy_opt_out"
    assert migrated.assistantPersonalContextEnabled is False

    # set_consent(False) keeps cloudPersonalizationConsent=True and preserves assistantPersonalContextEnabled=False
    updated, invalidated = cold_legacy.set_consent(
        "inst:legacy_no",
        ConsentUpdateRequestV3(
            cloudPersonalizationConsent=False,
            consentSource="legacy_client",
            invalidateSnapshot=True,
        ),
    )
    assert updated.cloudPersonalizationConsent is True
    assert updated.assistantPersonalContextEnabled is False
    assert updated.consentExplicitlySet is True
    assert updated.consentSource == "legacy_client"
    assert invalidated is False


def test_ei_v2_routes_permanent_consent_and_backup_sync(monkeypatch):
    adapter = _MockAdapter()
    _, repo_v3, _, headers = _setup_env(monkeypatch, adapter=adapter)
    client = TestClient(api.app)

    # Permanent-on Cloud Personalization: new unset user has consentActive=True on all EI v2 routes
    sig_r = client.post(
        "/ei/v2/signals/batch",
        headers=headers,
        json={
            "events": [
                {
                    "eventId": "ev-perm-consent-1",
                    "signalType": "TITLE_LIKE",
                    "targetKey": "mb_1",
                    "topics": ["Thriller"],
                    "createdAtMs": int(time.time() * 1000),
                }
            ]
        },
    )
    assert sig_r.status_code == 200
    assert sig_r.json()["acceptedCount"] == 1

    u_get = client.get("/ei/v2/understanding", headers=headers)
    assert u_get.status_code == 200
    assert u_get.json()["consentActive"] is True
    assert u_get.json()["exists"] is True

    u_ref = client.post("/ei/v2/understanding/refresh", headers=headers, json={"forceCloudSynthesis": False})
    assert u_ref.status_code == 200
    assert u_ref.json()["consentActive"] is True

    media_r = client.post(
        "/ei/v2/media/analyze",
        headers=headers,
        json={"items": [{"mediaKey": "m1", "title": "Dune", "genres": ["Sci-Fi"]}], "useCloudEnrichment": False},
    )
    assert media_r.status_code == 200

    rec_r = client.post(
        "/ei/v2/recommendations",
        headers=headers,
        json={
            "candidates": [
                {"mediaKey": "m1", "title": "Dune", "genres": ["Sci-Fi"], "isPopular": True, "imdbRating": 8.2},
                {"mediaKey": "m2", "title": "Arrival", "genres": ["Sci-Fi"], "imdbRating": 7.9},
            ],
            "useCloudModels": False,
        },
    )
    assert rec_r.status_code == 200
    assert "pickedForYou" in rec_r.json()

    # Sync push backs up library/watchlist/history/watch_cycle items and accepts signals
    now_ms = int(time.time() * 1000)
    push_r = client.post(
        "/ei/v2/sync/push",
        headers=headers,
        json={
            "deviceId": "dev-1",
            "items": [
                {
                    "entityType": "movie_watchlist",
                    "entityId": "mb_dune",
                    "updatedAtMs": now_ms,
                    "payload": {"title": "Dune"},
                },
                {
                    "entityType": "movie_watch_cycle",
                    "entityId": "cycle_mb_dune",
                    "updatedAtMs": now_ms,
                    "payload": {"cycleId": "c1", "status": "COMPLETED", "completedAtMs": now_ms},
                },
            ],
            "events": [
                {
                    "eventId": "ev-sync-allowed",
                    "signalType": "TITLE_LIKE",
                    "targetKey": "mb_dune",
                    "createdAtMs": now_ms,
                }
            ],
            "localProfileSnapshot": {
                "profileVersion": 9,
                "summaryNarrative": "Seed taste",
                "genrePreferences": {"thriller": 5.0},
            },
        },
    )
    assert push_r.status_code == 200
    push_data = push_r.json()
    assert push_data["appliedItems"] == 2
    assert push_data["acceptedSignals"] == 1
    assert push_data["profileVersion"] >= 1

    pull_r = client.get("/ei/v2/sync/pull?sinceMs=0", headers=headers)
    assert pull_r.status_code == 200
    pull_data = pull_r.json()
    etypes = {it["entityType"] for it in pull_data["items"]}
    assert etypes == {"movie_watchlist", "movie_watch_cycle"}
    assert pull_data["profileVersion"] >= 1


def test_movie_watch_cycle_monotonic_union_and_rewatch_count_max():
    # Use a minimal Firestore fake supporting .where()/.order_by()/.limit() for pull_sync_items
    from tests.test_ei_v3_storage_concurrency_security import _MemBatch, _MemSnap

    class _FilterQuery:
        def __init__(self, store, path, filters=None, limit_n=None):
            self._store = store
            self._path = path
            self._filters = list(filters or [])
            self._limit_n = limit_n

        def where(self, field, op, val):
            return _FilterQuery(self._store, self._path, self._filters + [(field, op, val)], self._limit_n)

        def order_by(self, *args, **kwargs):
            return self

        def limit(self, n):
            return _FilterQuery(self._store, self._path, self._filters, n)

        def stream(self):
            pfx = f"{self._path}/"
            out = []
            for k, v in list(self._store.items()):
                if not (k.startswith(pfx) and "/" not in k[len(pfx):]):
                    continue
                ok = True
                for f, op, val in self._filters:
                    fv = v.get(f, 0)
                    if op == ">" and not (fv > val):
                        ok = False
                    elif op == "==" and not (fv == val):
                        ok = False
                if ok:
                    doc_id = k[len(pfx):]
                    out.append(_MemSnap(doc_id, v, _SyncDocRef(self._store, k, doc_id)))
            return out[: self._limit_n] if self._limit_n is not None else out

    class _SyncDocRef:
        def __init__(self, store, path, doc_id):
            self._store = store
            self._path = path
            self.id = doc_id

        def collection(self, name):
            return _SyncColRef(self._store, f"{self._path}/{name}")

        def get(self):
            return _MemSnap(self.id, self._store.get(self._path), self)

        def set(self, data, merge=False):
            if merge and isinstance(self._store.get(self._path), dict):
                merged = dict(self._store[self._path])
                merged.update(data)
                self._store[self._path] = merged
            else:
                self._store[self._path] = dict(data)

        def delete(self):
            self._store.pop(self._path, None)

    class _SyncColRef(_FilterQuery):
        def document(self, doc_id):
            return _SyncDocRef(self._store, f"{self._path}/{doc_id}", doc_id)

    class _SyncDb:
        def __init__(self):
            self.docs = {}

        def collection(self, name):
            return _SyncColRef(self.docs, name)

        def get_all(self, refs):
            return [r.get() for r in refs]

        def batch(self):
            return _MemBatch()

    db = _SyncDb()
    repo = FirestoreEiRepository(db_override=db)
    scope = "acct:sync1"

    # 1. Single-cycle envelope: COMPLETED never regresses to ACTIVE or gets deleted by newer LWW
    repo.upsert_sync_items(
        scope,
        [
            SyncEntityEnvelope(
                entityType="movie_watch_cycle",
                entityId="c1",
                updatedAtMs=1000,
                payload={"cycleId": "c1", "status": "COMPLETED", "completedAtMs": 900, "verifiedRewatchCount": 2},
            )
        ],
    )
    repo.upsert_sync_items(
        scope,
        [
            SyncEntityEnvelope(
                entityType="movie_watch_cycle",
                entityId="c1",
                updatedAtMs=2000,
                deleted=True,
                payload={"cycleId": "c1", "status": "ACTIVE", "verifiedRewatchCount": 1},
            )
        ],
    )
    items, _, _ = repo.pull_sync_items(scope, since_ms=0)
    c1 = next(i for i in items if i.entityType == "movie_watch_cycle" and i.entityId == "c1")
    assert c1.deleted is False
    assert c1.payload["status"] == "COMPLETED"
    assert c1.payload["verifiedRewatchCount"] == 2
    assert c1.payload["completedAtMs"] == 900

    # 2. List-based cycle union merge keeps distinct cycles and never regresses completed cycle
    repo.upsert_sync_items(
        scope,
        [
            SyncEntityEnvelope(
                entityType="movie_watch_cycle",
                entityId="mb_show",
                updatedAtMs=1000,
                payload={"cycles": [{"cycleId": "cy_a", "status": "COMPLETED", "completedAtMs": 800}]},
            )
        ],
    )
    repo.upsert_sync_items(
        scope,
        [
            SyncEntityEnvelope(
                entityType="movie_watch_cycle",
                entityId="mb_show",
                updatedAtMs=1500,
                payload={
                    "cycles": [
                        {"cycleId": "cy_a", "status": "ACTIVE"},
                        {"cycleId": "cy_b", "status": "ACTIVE", "startedAtMs": 1400},
                    ]
                },
            )
        ],
    )
    items2, _, _ = repo.pull_sync_items(scope, since_ms=0)
    show_cycles = next(i for i in items2 if i.entityType == "movie_watch_cycle" and i.entityId == "mb_show")
    by_cid = {c["cycleId"]: c for c in show_cycles.payload["cycles"]}
    assert set(by_cid.keys()) == {"cy_a", "cy_b"}
    assert by_cid["cy_a"]["status"] == "COMPLETED"

    # 3. movie_watch_history verifiedRewatchCount uses max() even when incoming ts is older or newer
    repo.upsert_sync_items(
        scope,
        [
            SyncEntityEnvelope(
                entityType="movie_watch_history",
                entityId="mb_film",
                updatedAtMs=5000,
                payload={"title": "Inception", "verifiedRewatchCount": 3},
            )
        ],
    )
    repo.upsert_sync_items(
        scope,
        [
            SyncEntityEnvelope(
                entityType="movie_watch_history",
                entityId="mb_film",
                updatedAtMs=6000,
                payload={"title": "Inception", "verifiedRewatchCount": 1},
            )
        ],
    )
    repo.upsert_sync_items(
        scope,
        [
            SyncEntityEnvelope(
                entityType="movie_watch_history",
                entityId="mb_film",
                updatedAtMs=4000,
                payload={"title": "Inception", "verifiedRewatchCount": 5},
            )
        ],
    )
    items3, _, _ = repo.pull_sync_items(scope, since_ms=0)
    hist = next(i for i in items3 if i.entityType == "movie_watch_history" and i.entityId == "mb_film")
    assert hist.updatedAtMs == 6000
    assert hist.payload["verifiedRewatchCount"] == 5


def test_storage_backend_label_accuracy(monkeypatch):
    import storage.sqlite_firestore as sq

    # 1. in_memory when db is None
    monkeypatch.setattr(sq, "is_sqlite_backend_enabled", lambda: False)
    r_v2_mem = FirestoreEiRepository(db_override=None)
    r_v3_mem = EiV3Repository(db_override=None)
    monkeypatch.setattr(r_v2_mem, "_get_client", lambda: None)
    monkeypatch.setattr(r_v3_mem, "_get_db", lambda: None)
    assert r_v2_mem.get_operational_stats()["storageBackend"] == "in_memory"
    assert r_v3_mem.get_operational_stats()["storageBackend"] == "in_memory"

    # 2. firestore when db present and sqlite disabled
    fake_db = _MemFirestore()
    r_v2_fs = FirestoreEiRepository(db_override=fake_db)
    r_v3_fs = EiV3Repository(db_override=fake_db)
    assert r_v2_fs.get_operational_stats()["storageBackend"] == "firestore"
    assert r_v3_fs.get_operational_stats()["storageBackend"] == "firestore"

    # 3. sqlite when is_sqlite_backend_enabled() is True
    monkeypatch.setattr(sq, "is_sqlite_backend_enabled", lambda: True)
    assert r_v2_fs.get_operational_stats()["storageBackend"] == "sqlite"
    assert r_v3_fs.get_operational_stats()["storageBackend"] == "sqlite"


def test_next_best_watch_tonights_three_single_pass_and_grounded_reasons(monkeypatch):
    adapter = _MockAdapter()
    gemini_calls = 0

    async def composer_gen(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal gemini_calls
        gemini_calls += 1
        sys_txt = json.dumps(payload.get("system_instruction", {}))
        if "User Understanding" in sys_txt:
            return {
                "candidates": [{"content": {"parts": [{"text": json.dumps({
                    "summaryNarrative": "Loves sci-fi mysteries.",
                    "longTermInterests": {"sci-fi": 2.4, "thriller": 2.0},
                })}]}}],
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 20},
            }
        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps({
                "rails": [
                    {
                        "id": "picked_for_you",
                        "title": "Picked For You",
                        "strategy": "picked_for_you",
                        "reasoning": "Sci-fi and thriller favourites.",
                        "mediaKeys": ["moviebox:t1", "moviebox:t2", "moviebox:t3"],
                    }
                ],
                "nextBestWatchKey": "moviebox:t1",
                # Ungrounded fabricated claim -> must be replaced!
                "nextBestWatchReason": "Because you watched Inception yesterday and a new episode just dropped!",
                "tonightsThreeKeys": ["moviebox:t1", "moviebox:t2", "moviebox:t3"],
                "tonightsThreeReasons": [
                    "Sharp sci-fi thriller match for your queue.",
                    "Since you loved Breaking Bad, try this!",
                    "Gripping mystery pick.",
                ],
                "tonightsBackupKeys": ["moviebox:t4", "moviebox:t5", "moviebox:t6"],
            })}]}}],
            "usageMetadata": {"promptTokenCount": 80, "candidatesTokenCount": 40},
        }

    adapter.gen_handler = composer_gen
    _, repo_v3, gw, headers = _setup_env(monkeypatch, adapter=adapter)
    client = TestClient(api.app)

    # Seed 7 distinct genres so Tonight's 3 and Backups are rich and distinct
    v3_catalog.index_upstream_payload_safely(
        {
            "items": [
                {"id": "t1", "title": "Arrival", "subjectType": 1, "genre": "Sci-Fi", "imdbRatingValue": "7.9"},
                {"id": "t2", "title": "Prisoners", "subjectType": 1, "genre": "Thriller", "imdbRatingValue": "8.1"},
                {"id": "t3", "title": "Parasite", "subjectType": 1, "genre": "Drama", "imdbRatingValue": "8.5"},
                {"id": "t4", "title": "Knives Out", "subjectType": 1, "genre": "Mystery", "imdbRatingValue": "7.9"},
                {"id": "t5", "title": "Toy Story", "subjectType": 1, "genre": "Animation", "imdbRatingValue": "8.3"},
                {"id": "t6", "title": "Mad Max", "subjectType": 1, "genre": "Action", "imdbRatingValue": "8.1"},
                {"id": "t7", "title": "Soul", "subjectType": 1, "genre": "Comedy", "imdbRatingValue": "8.0"},
            ]
        }
    )

    # Non-personalized compose (policy.eiV3Enabled=False) still returns NBW + Tonight's 3 + Backups with zero personal claims
    base_policy = gw.get_policy()
    paused_policy = base_policy.model_copy(update={"eiV3Enabled": False})
    gw._policy_loader = lambda: paused_policy
    np_res = client.post("/ei/v3/compose", headers=headers, json={"refresh": True, "includeTonightsThree": True})
    assert np_res.status_code == 200
    np_comp = np_res.json()["composition"]
    assert np_comp["personalized"] is False
    assert np_comp["nextBestWatch"] is not None
    assert len(np_comp["tonightsThree"]) == 3
    assert len(np_comp["tonightsBackups"]) == 3
    assert "your" not in np_comp["nextBestWatch"]["whyThisReason"].lower()
    assert gemini_calls == 0

    # Re-enable EI 3.0 and compose personalized snapshot
    gw._policy_loader = lambda: base_policy
    scope_key = client.get("/ei/v3/consent", headers=headers).json()["scopeKey"]
    repo_v3.save_profile(
        scope_key,
        UserUnderstandingProfileV3(
            scopeKey=scope_key,
            profileVersion=2,
            dirty=False,
            longTermInterests={"sci-fi": 2.4, "thriller": 2.0},
        ),
    )
    p_res = client.post("/ei/v3/compose", headers=headers, json={"refresh": True, "includeTonightsThree": True})
    assert p_res.status_code == 200
    p_comp = p_res.json()["composition"]
    assert p_comp["personalized"] is True
    assert p_comp["experimentId"] == "ei_v3_nbw_t3"
    assert p_comp["policyVersion"] == "v3.3-candidate-coverage"
    assert p_comp["nextBestWatch"]["mediaKey"] == "moviebox:t1"
    # Fabricated watch/episode claim MUST be replaced with grounded copy
    nbw_reason = p_comp["nextBestWatch"]["whyThisReason"].lower()
    assert "inception" not in nbw_reason
    assert "new episode" not in nbw_reason
    assert len(p_comp["tonightsThree"]) == 3
    t3_keys = {p["mediaKey"] for p in p_comp["tonightsThree"]}
    backup_keys = {p["mediaKey"] for p in p_comp["tonightsBackups"]}
    assert len(t3_keys) == 3
    assert len(backup_keys) == 3
    assert t3_keys.isdisjoint(backup_keys)
    # Fabricated "since you loved Breaking Bad" must be replaced
    assert "breaking bad" not in p_comp["tonightsThree"][1]["whyThisReason"].lower()
    # Exactly 1 homepage composition Gemini call (zero extra calls per card!)
    assert gemini_calls == 1


def test_server_side_swr_schedules_non_blocking_refresh(monkeypatch):
    adapter = _MockAdapter()
    _, repo_v3, _, _ = _setup_env(monkeypatch, adapter=adapter)
    scope = "inst:swr_user"
    repo_v3.set_consent(scope, ConsentUpdateRequestV3(cloudPersonalizationConsent=True))
    v3_catalog.index_upstream_payload_safely(
        {"items": [{"id": "swr1", "title": "Solaris", "subjectType": 1, "genre": "Sci-Fi", "imdbRatingValue": "8.0"}]}
    )
    now = int(time.time() * 1000)
    repo_v3.save_profile(scope, UserUnderstandingProfileV3(scopeKey=scope, profileVersion=1, dirty=False))
    stale = HomepageCompositionV3(
        snapshotId="snap-stale",
        policyVersion="v3.3-candidate-coverage",
        scopeKey=scope,
        profileVersion=1,
        generatedAtMs=now - 10_000,
        expiresAtMs=now - 1000,
        staleUntilMs=now + 60_000,
        personalized=True,
        rails=[HomepageRailV3(id="r1", title="R1", items=[HomepageRailItemV3(mediaKey="moviebox:swr1", title="Solaris")])],
    )
    repo_v3.save_snapshot(scope, stale)

    called_scopes = []

    async def fake_compose(sk, req):
        if req.refresh:
            called_scopes.append(sk)
            return None
        return await orig_compose(sk, req)

    orig_compose = v3_composer.compose_homepage_v3

    async def run_check():
        # Return STALE immediately AND schedule background task
        monkeypatch.setattr(v3_composer, "compose_homepage_v3", fake_compose)
        resp = await orig_compose(scope, v3_composer.ComposeRequestV3(refresh=False))
        assert resp.composition.refreshStatus == "STALE"
        assert resp.servedFromCache is True
        assert resp.refreshTriggered is True
        # Wait for scheduled background task to finish
        for t in list(v3_composer._BACKGROUND_SWR_TASKS):
            await t
        assert called_scopes == [scope]

    asyncio.run(run_check())


def test_semantic_dedupe_legacy_rewatch_and_alias_matching():
    repo = EiV3Repository()
    rec = CatalogRecordV3(
        mediaKey="moviebox:99",
        canonicalId="imdb:tt0000099",
        imdbId="tt0000099",
        title="Oldboy",
        genres=["Thriller", "Mystery"],
    )
    repo.upsert_catalog_records([rec])

    # Alias matching resolves device-local UUID via metadata imdbId / providerKey
    resolved = repo.resolve_catalog_records_batch(
        ["local-uuid-1234"],
        metadata_by_key={"local-uuid-1234": {"imdbId": "tt0000099"}},
    )
    assert "local-uuid-1234" in resolved
    assert resolved["local-uuid-1234"].canonicalId == "imdb:tt0000099"

    # Legacy unverified rewatch event must NOT reinforce taste weights
    prof0 = UserUnderstandingProfileV3(scopeKey="u1", consentActive=True)
    ev_legacy = EiV3Event(
        eventId="ev-leg-1",
        signalType="REWATCH",
        targetKey="moviebox:99",
        topics=["Thriller"],
        createdAtMs=1000,
        metadata={"isLegacyUnverified": True, "legacyRewatchCount": 4},
    )
    prof_leg = v3_understanding.apply_events_deterministic_v3(prof0, [ev_legacy], catalog_by_key={"moviebox:99": rec})
    assert prof_leg.longTermInterests == {}

    # Cycle-scoped semantic deduplication prevents double-counting even AFTER processedEventIds rolls over
    ev_c1 = EiV3Event(
        eventId="ev-cycle-first",
        signalType="WATCH_COMPLETED",
        targetKey="local-uuid-1234",
        topics=["Thriller"],
        createdAtMs=2000,
        metadata={"cycleId": "cyc_alpha", "imdbId": "tt0000099"},
    )
    prof1 = v3_understanding.apply_events_deterministic_v3(prof0, [ev_c1], catalog_by_key={"local-uuid-1234": rec})
    w_once = prof1.longTermInterests["thriller"]
    assert w_once > 0

    # Simulate processedEventIds rolling over with 250 unrelated IDs
    prof1.processedEventIds = [f"filler_{i}" for i in range(MAX_PROCESSED_EVENT_IDS)]
    ev_c1_replay = EiV3Event(
        eventId="ev-cycle-replayed-new-id",
        signalType="WATCH_COMPLETED",
        targetKey="moviebox:99",
        topics=["Thriller"],
        createdAtMs=3000,
        metadata={"cycleId": "cyc_alpha"},
    )
    prof2 = v3_understanding.apply_events_deterministic_v3(prof1, [ev_c1_replay], catalog_by_key={"moviebox:99": rec})
    assert prof2.longTermInterests["thriller"] == w_once

    # A genuine NEW cycleId DOES reinforce weights!
    ev_c2 = EiV3Event(
        eventId="ev-cycle-second",
        signalType="REWATCH",
        targetKey="moviebox:99",
        topics=["Thriller"],
        createdAtMs=4000,
        metadata={"cycleId": "cyc_beta"},
    )
    prof3 = v3_understanding.apply_events_deterministic_v3(prof2, [ev_c2], catalog_by_key={"moviebox:99": rec})
    assert prof3.longTermInterests["thriller"] > w_once


def test_feedback_legacy_normalization_immediate_mutation_pruning_undo_and_durable_rollups(monkeypatch):
    db = _MemFirestore()
    _, repo_v3, _, headers = _setup_env(monkeypatch, db=db)
    client = TestClient(api.app)
    client.post("/ei/v3/consent", headers=headers, json={"cloudPersonalizationConsent": True})
    scope_key = client.get("/ei/v3/consent", headers=headers).json()["scopeKey"]

    # Seed snapshot with NBW, Tonight's 3, Backups, and rail
    snap = HomepageCompositionV3(
        snapshotId="snap-fb",
        scopeKey=scope_key,
        personalized=True,
        nextBestWatch=NextBestWatchDecisionV3(mediaKey="moviebox:a", title="Alpha"),
        tonightsThree=[
            TonightsPickV3(mediaKey="moviebox:a", title="Alpha"),
            TonightsPickV3(mediaKey="moviebox:b", title="Beta"),
            TonightsPickV3(mediaKey="moviebox:c", title="Gamma"),
        ],
        tonightsBackups=[
            TonightsPickV3(mediaKey="moviebox:d", title="Delta"),
        ],
        rails=[
            HomepageRailV3(
                id="r1",
                title="Picks",
                items=[
                    HomepageRailItemV3(mediaKey="moviebox:a", title="Alpha"),
                    HomepageRailItemV3(mediaKey="moviebox:b", title="Beta"),
                ],
            )
        ],
    )
    repo_v3.save_snapshot(scope_key, snap)

    now = int(time.time() * 1000)
    # Send legacy action names ("like", "dislike", "hide")
    fb_res = client.post(
        "/ei/v3/feedback",
        headers=headers,
        json={
            "events": [
                {"feedbackId": "fb-like-1", "recommendationId": "r1", "mediaKey": "moviebox:b", "action": "like", "genres": ["Drama"], "createdAtMs": now},
                {"feedbackId": "fb-dis-1", "recommendationId": "r1", "mediaKey": "moviebox:a", "action": "dislike", "genres": ["Horror"], "createdAtMs": now + 1},
                {"feedbackId": "fb-hide-1", "recommendationId": "r1", "mediaKey": "moviebox:c", "action": "hide", "createdAtMs": now + 2},
                {"feedbackId": "fb-imp-1", "recommendationId": "r1", "mediaKey": "moviebox:b", "action": "impression", "createdAtMs": now + 3},
            ]
        },
    )
    assert fb_res.status_code == 200
    assert fb_res.json()["acceptedCount"] == 4

    # Immediate profile mutation verified
    prof = repo_v3.get_profile(scope_key)
    assert prof is not None
    assert prof.explicitPreferences["title:moviebox:b"] > 0
    assert prof.negativePreferences["title:moviebox:a"] >= 1.6
    assert prof.negativePreferences["title:moviebox:c"] >= 1.1

    # Immediate snapshot pruning promoted Beta to NBW and Delta into Tonight's 3
    pruned = repo_v3.get_snapshot(scope_key)
    assert pruned is not None
    assert pruned.nextBestWatch is not None and pruned.nextBestWatch.mediaKey == "moviebox:b"
    assert [p.mediaKey for p in pruned.tonightsThree] == ["moviebox:b", "moviebox:d"]
    assert pruned.tonightsBackups == []
    assert [i.mediaKey for i in pruned.rails[0].items] == ["moviebox:b"]

    # Undo: reaction_cleared + unhide remove preferences cleanly
    undo_res = client.post(
        "/ei/v3/feedback",
        headers=headers,
        json={
            "events": [
                {"feedbackId": "fb-clr-1", "recommendationId": "r1", "mediaKey": "moviebox:b", "action": "reaction_cleared", "createdAtMs": now + 10},
                {"feedbackId": "fb-unh-1", "recommendationId": "r1", "mediaKey": "moviebox:c", "action": "unhide", "createdAtMs": now + 11},
            ]
        },
    )
    assert undo_res.status_code == 200
    prof_after = repo_v3.get_profile(scope_key)
    assert prof_after is not None
    assert "title:moviebox:b" not in prof_after.explicitPreferences
    assert "title:moviebox:c" not in prof_after.negativePreferences

    # Simulate cold worker restart -> admin overview still reports durable reaction & quality rollups!
    cold_v3 = reset_ei_v3_repository_for_testing(EiV3Repository(prefix="ret", db_override=db))
    assert cold_v3._daily_stats_by_day == {}
    app_dep_override = api.app.dependency_overrides
    app_dep_override[config_auth.require_admin_auth] = lambda: AdminPrincipal(uid="admin", email="a@b.c", role="admin")
    try:
        from ei.routes import invalidate_admin_ei_overview_cache

        invalidate_admin_ei_overview_cache()
        ov = client.get("/config/v1/admin/ei/overview?refresh=1")
        assert ov.status_code == 200
        v3_stats = ov.json()["experienceIntelligenceV3"]
        assert v3_stats["reactionCounts"]["titleLikes"] >= 1
        assert v3_stats["reactionCounts"]["titleDislikes"] >= 1
        assert v3_stats["reactionCounts"]["dismissals"] >= 1
        assert v3_stats["reactionCounts"]["unhides"] >= 1
        assert v3_stats["reactionCounts"]["reactionsCleared"] >= 1
        assert v3_stats["aggregateQuality"]["impressions"] >= 1
    finally:
        app_dep_override.pop(config_auth.require_admin_auth, None)
