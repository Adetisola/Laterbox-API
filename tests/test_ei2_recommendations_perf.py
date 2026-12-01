"""Tests for batched media profile resolution, bounded concurrency, and fallback isolation in EI 2.0."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List, Optional, Sequence
from unittest.mock import patch

from ei import recommendations
from ei.models import (
    CloudUserProfile,
    ExplicitTitleFeedbackRecord,
    MediaCatalogueItemInput,
    MediaContentProfileV2,
    RecommendationRequestV2,
)
from ei.repository import (
    FirestoreEiRepository,
    InMemoryEiRepository,
    set_ei_repository_for_testing,
)
from gateway import (
    GatewayRuntimeConfig,
    ModelGateway,
    reset_model_gateway_for_testing,
)


class _CountingBatchRepo(InMemoryEiRepository):
    def __init__(self) -> None:
        super().__init__()
        self.single_profile_reads = 0
        self.batch_profile_reads = 0
        self.batch_key_counts: List[int] = []

    def get_media_profile(self, media_key: str) -> Optional[MediaContentProfileV2]:
        self.single_profile_reads += 1
        return super().get_media_profile(media_key)

    def get_media_profiles_batch(self, media_keys: Sequence[str]) -> Dict[str, MediaContentProfileV2]:
        self.batch_profile_reads += 1
        self.batch_key_counts.append(len(list(media_keys)))
        return super().get_media_profiles_batch(media_keys)


class _FakeSnap:
    def __init__(self, doc_id: str, data: Optional[Dict[str, Any]]) -> None:
        self.id = doc_id
        self._data = data
        self.exists = data is not None

    def to_dict(self) -> Optional[Dict[str, Any]]:
        return self._data


class _FakeDocRef:
    def __init__(self, doc_id: str) -> None:
        self.id = doc_id


class _FakeCollection:
    def __init__(self, docs: Dict[str, Dict[str, Any]]) -> None:
        self._docs = docs

    def document(self, doc_id: str) -> _FakeDocRef:
        return _FakeDocRef(doc_id)


class _FakeFirestoreDb:
    def __init__(self, docs_by_id: Dict[str, Dict[str, Any]]) -> None:
        self._docs = docs_by_id
        self.get_all_calls: List[int] = []

    def collection(self, name: str) -> _FakeCollection:
        _ = name
        return _FakeCollection(self._docs)

    def get_all(self, refs: List[_FakeDocRef]) -> List[_FakeSnap]:
        self.get_all_calls.append(len(refs))
        return [_FakeSnap(r.id, self._docs.get(r.id)) for r in refs]


class _TrackingModelAdapter:
    def __init__(self) -> None:
        self.decide_calls = 0
        self.generate_calls = 0

    def is_configured(self) -> bool:
        return True

    async def generate_content(self, *, model: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
        _ = (model, payload, timeout_sec)
        self.generate_calls += 1
        await asyncio.sleep(0.02)
        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps({"adjustments": []})}]}}],
            "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 20, "totalTokenCount": 70},
        }

    async def decide(self, *, model: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
        _ = (model, timeout_sec)
        self.decide_calls += 1
        await asyncio.sleep(0.02)
        questions = payload.get("questions") or {}
        answers = {}
        for k, q in questions.items():
            if q.get("type") == "noul":
                answers[k] = {"type": "noul", "noul": 0.12, "confidence": 0.88}
            else:
                probs = {"0": 0.02, "1": 0.03, "2": 0.10, "3": 0.35, "4": 0.50}
                score = sum(int(lvl) * p for lvl, p in probs.items())
                answers[k] = {
                    "type": "score",
                    "score": score,
                    "probabilities": probs,
                    "confidence": 0.50,
                }
        return {"answers": answers, "usage": {"total_input_tokens": 50, "total_output_tokens": 0}}


def test_compute_recommendations_batches_media_profile_reads_and_deduplicates_candidates() -> None:
    async def _run() -> None:
        repo = _CountingBatchRepo()
        set_ei_repository_for_testing(repo)
        now = int(time.time() * 1000)
        try:
            candidates = []
            for i in range(40):
                mk = f"moviebox:m_{i}"
                repo.save_media_profile(
                    MediaContentProfileV2(
                        mediaKey=mk,
                        title=f"Title {i}",
                        metadataVersion="ver_0001",
                        genres=["Sci-Fi"],
                        narrativeThemes=["space"],
                        confidence=0.8,
                        metadataQuality=0.8,
                        updatedAtMs=now,
                    )
                )
                candidates.append(MediaCatalogueItemInput(mediaKey=mk, title=f"Title {i}", genres=["Sci-Fi"]))

            # Inject duplicate candidates and liked anchor
            dup_candidates = candidates + [candidates[0], candidates[1]]
            repo.save_profile(
                "acct:batch_test",
                CloudUserProfile(
                    scopeKey="acct:batch_test",
                    genrePreferences={"sci-fi": 2.0},
                    explicitTitleFeedback=[
                        ExplicitTitleFeedbackRecord(
                            mediaKey="moviebox:anchor_1",
                            title="Anchor Film",
                            reaction="LIKE",
                            genres=["Sci-Fi"],
                            updatedAtMs=now,
                        )
                    ],
                ),
            )
            repo.save_media_profile(
                MediaContentProfileV2(
                    mediaKey="moviebox:anchor_1",
                    title="Anchor Film",
                    metadataVersion="ver_0001",
                    genres=["Sci-Fi"],
                    narrativeThemes=["space"],
                    metadataQuality=0.8,
                )
            )

            resp = await compute_recommendations_sync_bridge(
                "acct:batch_test",
                RecommendationRequestV2(candidates=dup_candidates, useCloudModels=False),
            )
            assert repo.batch_profile_reads == 1
            assert repo.single_profile_reads == 0
            assert repo.batch_key_counts[0] == 41  # 40 unique candidates + 1 anchor
            picked_keys = [p.mediaKey for p in resp.pickedForYou]
            assert len(picked_keys) == len(set(picked_keys))
        finally:
            set_ei_repository_for_testing(None)

    asyncio.run(_run())


async def compute_recommendations_sync_bridge(scope_key: str, req: RecommendationRequestV2):
    return await recommendations.compute_recommendations_v2(scope_key, req)


def test_firestore_batch_media_profile_uses_get_all_chunked_and_warms_cache() -> None:
    docs = {
        f"moviebox:item_{i}": MediaContentProfileV2(
            mediaKey=f"moviebox:item_{i}",
            title=f"Title {i}",
            metadataVersion="ver_0001",
            genres=["Drama"],
        ).model_dump(mode="json")
        for i in range(250)
    }
    fake_db = _FakeFirestoreDb(docs)
    fs_repo = FirestoreEiRepository()
    fs_repo._client = fake_db
    keys = [f"moviebox:item_{i}" for i in range(250)]

    first_res = fs_repo.get_media_profiles_batch(keys)
    assert len(first_res) == 250
    assert fake_db.get_all_calls == [200, 50]

    # Second lookup hits in-memory fallback cache with 0 Firestore calls
    second_res = fs_repo.get_media_profiles_batch(keys)
    assert len(second_res) == 250
    assert fake_db.get_all_calls == [200, 50]


def test_bounded_enrichment_isolates_failures_and_runs_d1_rerank_with_versioned_cache() -> None:
    async def _run() -> None:
        repo = _CountingBatchRepo()
        set_ei_repository_for_testing(repo)
        adapter = _TrackingModelAdapter()
        gw = ModelGateway(
            adapter=adapter,
            policy_loader=lambda: GatewayRuntimeConfig(geminiApiKey="test-key", enabled=True),
        )
        reset_model_gateway_for_testing(gw)
        try:
            from ei.models import UserFacetRecord

            repo.save_profile(
                "acct:enrich_test",
                CloudUserProfile(
                    scopeKey="acct:enrich_test",
                    profileVersion=1,
                    genrePreferences={"sci-fi": 2.0},
                    facets=[
                        UserFacetRecord(
                            facetKey="interest:movies:sci_fi",
                            facetType="ENDURING_INTEREST",
                            surfaceScope="MOVIES",
                            displayLabel="Sci-Fi",
                            score=2.0,
                            confidence=0.9,
                        )
                    ],
                ),
            )
            candidates = [
                MediaCatalogueItemInput(
                    mediaKey=f"moviebox:e_{i}",
                    title=f"Candidate {i}",
                    genres=["Sci-Fi"],
                    synopsis="A deeply detailed science fiction story spanning decades and stars across galaxies.",
                )
                for i in range(4)
            ]

            async def _fake_enrich(item: MediaCatalogueItemInput, **kwargs: Any):
                _ = kwargs
                if item.mediaKey == "moviebox:e_1":
                    raise RuntimeError("transient single item failure")
                return (
                    MediaContentProfileV2(
                        mediaKey=item.mediaKey,
                        title=item.title,
                        metadataVersion="ver_0002",
                        enrichedBy="gemini",
                        genres=item.genres,
                        confidence=0.9,
                        metadataQuality=0.9,
                    ),
                    False,
                    True,
                )

            with patch.object(recommendations, "enrich_media_item", side_effect=_fake_enrich):
                resp = await recommendations.compute_recommendations_v2(
                    "acct:enrich_test",
                    RecommendationRequestV2(candidates=candidates, useCloudModels=True),
                )
            assert resp.degradedToDeterministic is True
            assert len(resp.pickedForYou) == 4
            assert resp.usedDecision1 is True
            assert resp.usedCloudModel is True
            # Failed item fell back deterministically without aborting batch or other enriched profiles
            enriched_by_key = {p.mediaKey: p for p in resp.enrichedProfiles}
            assert enriched_by_key["moviebox:e_0"].enrichedBy == "gemini"
            assert enriched_by_key["moviebox:e_1"].enrichedBy == "deterministic"

            # Changing seedProfile or candidate synopsis must bypass stale gateway cache
            calls_before = (adapter.decide_calls, adapter.generate_calls)
            mutated_candidates = [candidates[0].model_copy(update={"synopsis": "Updated brand new storyline across wormholes."})] + candidates[1:]
            with patch.object(recommendations, "enrich_media_item", side_effect=_fake_enrich):
                await recommendations.compute_recommendations_v2(
                    "acct:enrich_test",
                    RecommendationRequestV2(candidates=mutated_candidates, useCloudModels=True),
                )
            assert adapter.decide_calls > calls_before[0]
            assert adapter.generate_calls > calls_before[1]
        finally:
            set_ei_repository_for_testing(None)
            reset_model_gateway_for_testing(None)

    asyncio.run(_run())


def test_cold_user_recommendations_skip_candidate_firestore_reads_and_repo_caches_misses() -> None:
    async def _run() -> None:
        repo = _CountingBatchRepo()
        set_ei_repository_for_testing(repo)
        try:
            candidates = [
                MediaCatalogueItemInput(mediaKey=f"moviebox:cold_{i}", title=f"Cold {i}", genres=["Action"], isPopular=True)
                for i in range(60)
            ]
            resp = await recommendations.compute_recommendations_v2(
                "guest:brand_new_user",
                RecommendationRequestV2(candidates=candidates, useCloudModels=False),
            )
            assert repo.batch_profile_reads == 0
            assert len(resp.pickedForYou) > 0
        finally:
            set_ei_repository_for_testing(None)

    asyncio.run(_run())

    # Negative-cache verification on FirestoreEiRepository
    fake_db = _FakeFirestoreDb({})
    fs_repo = FirestoreEiRepository()
    fs_repo._client = fake_db
    miss_keys = [f"moviebox:missing_{i}" for i in range(50)]

    first = fs_repo.get_media_profiles_batch(miss_keys)
    assert first == {}
    assert fake_db.get_all_calls == [50]

    # Second batch call for missing keys hits negative cache -> 0 Firestore reads
    second = fs_repo.get_media_profiles_batch(miss_keys)
    assert second == {}
    assert fake_db.get_all_calls == [50]


def test_synthesize_user_understanding_skips_signal_scan_when_cloud_disabled() -> None:
    from ei import user_understanding
    from ei.models import EiSignalEvent

    class _SignalCountingRepo(InMemoryEiRepository):
        def __init__(self) -> None:
            super().__init__()
            self.signal_list_calls = 0

        def list_recent_signals(self, scope_key: str, limit: int = 120):
            self.signal_list_calls += 1
            return super().list_recent_signals(scope_key, limit=limit)

    async def _run() -> None:
        repo = _SignalCountingRepo()
        set_ei_repository_for_testing(repo)
        try:
            ev = EiSignalEvent(
                eventId="sig_no_scan_1",
                signalType="MEDIA_DETAIL_VIEW",
                surfaceScope="MOVIES",
                entityId="moviebox:10",
                topics=["Sci-Fi"],
                isMediaCue=True,
                createdAtMs=int(time.time() * 1000),
            )
            prof, used_cloud = await user_understanding.synthesize_user_understanding(
                "guest:no_scan",
                new_events=[ev],
                use_cloud_model=False,
            )
            assert used_cloud is False
            assert prof.scopeKey == "guest:no_scan"
            assert repo.signal_list_calls == 0
        finally:
            set_ei_repository_for_testing(None)

    asyncio.run(_run())


def test_firestore_recommendation_read_counts_invalidation_isolation_and_concurrency() -> None:
    import copy
    from concurrent.futures import ThreadPoolExecutor
    from ei.models import EiSignalEvent, UserFacetRecord

    class _CountingSnap:
        def __init__(self, doc_id: str, data: Optional[Dict[str, Any]], ref: "_CountingDocRef") -> None:
            self.id = doc_id
            self._data = copy.deepcopy(data) if data is not None else None
            self.exists = data is not None
            self.reference = ref

        def to_dict(self) -> Optional[Dict[str, Any]]:
            return copy.deepcopy(self._data) if self._data is not None else None

    class _CountingDocRef:
        def __init__(self, db: "_CountingFsDb", path: tuple[str, ...]) -> None:
            self._db = db
            self._path = path
            self.id = path[-1]

        def collection(self, name: str) -> "_CountingColRef":
            return _CountingColRef(self._db, self._path + (name,))

        def get(self) -> _CountingSnap:
            self._db.single_gets += 1
            return _CountingSnap(self.id, self._db.docs.get(self._path), self)

        def set(self, data: Dict[str, Any], merge: bool = False) -> None:
            self._db.writes += 1
            if merge and self._path in self._db.docs:
                merged = copy.deepcopy(self._db.docs[self._path])
                merged.update(copy.deepcopy(data))
                self._db.docs[self._path] = merged
            else:
                self._db.docs[self._path] = copy.deepcopy(data)

        def delete(self) -> None:
            self._db.docs.pop(self._path, None)

    class _CountingQuery:
        def __init__(self, db: "_CountingFsDb", path: tuple[str, ...], limit_n: Optional[int] = None) -> None:
            self._db = db
            self._path = path
            self._limit_n = limit_n

        def order_by(self, field: str, direction: str = "ASCENDING") -> "_CountingQuery":
            _ = (field, direction)
            return self

        def limit(self, n: int) -> "_CountingQuery":
            return _CountingQuery(self._db, self._path, limit_n=n)

        def stream(self):
            matched = [
                _CountingSnap(p[-1], data, _CountingDocRef(self._db, p))
                for p, data in self._db.docs.items()
                if len(p) == len(self._path) + 1 and p[:-1] == self._path
            ]
            if self._limit_n is not None:
                matched = matched[: self._limit_n]
            self._db.query_reads += max(1, len(matched))
            return matched

    class _CountingColRef:
        def __init__(self, db: "_CountingFsDb", path: tuple[str, ...]) -> None:
            self._db = db
            self._path = path

        def document(self, doc_id: str) -> _CountingDocRef:
            return _CountingDocRef(self._db, self._path + (doc_id,))

        def order_by(self, field: str, direction: str = "ASCENDING") -> _CountingQuery:
            return _CountingQuery(self._db, self._path).order_by(field, direction=direction)

        def limit(self, n: int) -> _CountingQuery:
            return _CountingQuery(self._db, self._path).limit(n)

    class _CountingBatch:
        def __init__(self, db: "_CountingFsDb") -> None:
            self._db = db
            self._ops: List[tuple[str, _CountingDocRef, Any, bool]] = []

        def set(self, ref: _CountingDocRef, data: Dict[str, Any], merge: bool = False) -> None:
            self._ops.append(("set", ref, data, merge))

        def delete(self, ref: _CountingDocRef) -> None:
            self._ops.append(("delete", ref, None, False))

        def commit(self) -> None:
            for kind, ref, data, merge in self._ops:
                if kind == "set":
                    ref.set(data, merge=merge)
                else:
                    ref.delete()

    class _CountingFsDb:
        def __init__(self) -> None:
            self.docs: Dict[tuple[str, ...], Dict[str, Any]] = {}
            self.single_gets = 0
            self.batch_get_refs = 0
            self.query_reads = 0
            self.writes = 0

        @property
        def total_reads(self) -> int:
            return self.single_gets + self.batch_get_refs + self.query_reads

        def collection(self, name: str) -> _CountingColRef:
            return _CountingColRef(self, (name,))

        def get_all(self, refs: List[_CountingDocRef]) -> List[_CountingSnap]:
            self.batch_get_refs += len(refs)
            return [_CountingSnap(r.id, self.docs.get(r._path), r) for r in refs]

        def batch(self) -> _CountingBatch:
            return _CountingBatch(self)

    fs_db = _CountingFsDb()
    fs_repo = FirestoreEiRepository(collection_prefix="t", db_override=fs_db)
    adapter = _TrackingModelAdapter()
    gw = ModelGateway(
        adapter=adapter,
        policy_loader=lambda: GatewayRuntimeConfig(geminiApiKey="test-key", enabled=True),
    )
    set_ei_repository_for_testing(fs_repo)
    reset_model_gateway_for_testing(gw)

    try:
        candidates = [
            MediaCatalogueItemInput(
                mediaKey=f"moviebox:rc_{i}",
                title=f"Candidate {i}",
                genres=["Sci-Fi"],
                synopsis="A deeply detailed sci-fi story spanning interstellar exploration and survival.",
                isPopular=True,
            )
            for i in range(30)
        ]

        # 1. Anonymous user with no stored profile: skips 30 candidate batch reads + skips candidate enrichment
        async def _anon_flow() -> None:
            r1 = await recommendations.compute_recommendations_v2(
                "guest:anon_1",
                RecommendationRequestV2(candidates=candidates, useCloudModels=True),
            )
            r2 = await recommendations.compute_recommendations_v2(
                "guest:anon_1",
                RecommendationRequestV2(candidates=candidates, useCloudModels=True),
            )
            assert len(r1.pickedForYou) > 0 and len(r2.pickedForYou) > 0

        asyncio.run(_anon_flow())
        assert fs_db.batch_get_refs == 0  # Zero candidate batch reads for cold anonymous user
        assert fs_db.single_gets == 1     # Second request hits 60s negative profile cache
        assert adapter.generate_calls == 0

        # 2. Seed two distinct authenticated accounts (account isolation)
        fs_repo.save_profile(
            "user:alice",
            CloudUserProfile(
                scopeKey="user:alice",
                genrePreferences={"sci-fi": 2.0},
                facets=[
                    UserFacetRecord(
                        facetKey="interest:movies:sci_fi",
                        facetType="ENDURING_INTEREST",
                        surfaceScope="MOVIES",
                        displayLabel="Sci-Fi",
                        score=2.0,
                        confidence=0.9,
                    )
                ],
            ),
        )
        fs_repo.save_profile(
            "user:bob",
            CloudUserProfile(
                scopeKey="user:bob",
                genrePreferences={"comedy": 2.0},
            ),
        )
        assert fs_repo.get_profile("user:alice").genrePreferences == {"sci-fi": 2.0}
        assert fs_repo.get_profile("user:bob").genrePreferences == {"comedy": 2.0}

        # 3. Authenticated Movies Home request: 1st warms miss/enrichment cache; 2nd does 0 Firestore reads & 0 new enrichment calls
        async def _auth_flow() -> None:
            reads_before = fs_db.total_reads
            await recommendations.compute_recommendations_v2(
                "user:alice",
                RecommendationRequestV2(candidates=candidates, useCloudModels=True),
            )
            reads_after_first = fs_db.total_reads
            enrich_calls_after_first = (adapter.decide_calls, adapter.generate_calls)
            assert reads_after_first > reads_before

            # Second identical Movies Home load -> 0 additional Firestore reads, 0 extra LLM calls
            await recommendations.compute_recommendations_v2(
                "user:alice",
                RecommendationRequestV2(candidates=candidates, useCloudModels=True),
            )
            assert fs_db.total_reads == reads_after_first
            assert (adapter.decide_calls, adapter.generate_calls) == enrich_calls_after_first

        asyncio.run(_auth_flow())

        # 4. Negative cache invalidation on save_media_profile
        assert fs_repo.get_media_profile("moviebox:fresh_miss") is None
        gets_before_cached_miss = fs_db.single_gets
        assert fs_repo.get_media_profile("moviebox:fresh_miss") is None
        assert fs_db.single_gets == gets_before_cached_miss
        fs_repo.save_media_profile(
            MediaContentProfileV2(mediaKey="moviebox:fresh_miss", title="Fresh Hit", metadataVersion="ver_0001")
        )
        assert fs_repo.get_media_profile("moviebox:fresh_miss").title == "Fresh Hit"

        # 5. Concurrent reads against cached repository do not race or corrupt caches
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [
                pool.submit(
                    fs_repo.get_media_profiles_batch,
                    [f"moviebox:rc_{i}" for i in range(10)],
                )
                for _ in range(16)
            ]
            for fut in futs:
                assert isinstance(fut.result(), dict)

        # 6. Signal & scope cache invalidation on delete_scope_data
        fs_repo.ingest_signals(
            "user:alice",
            [
                EiSignalEvent(
                    eventId="sig_del_1",
                    signalType="MEDIA_DETAIL_VIEW",
                    surfaceScope="MOVIES",
                    entityId="moviebox:rc_0",
                    createdAtMs=1_000,
                )
            ],
        )
        assert len(fs_repo.list_recent_signals("user:alice", limit=10)) == 1
        assert fs_repo.delete_scope_data("user:alice") is True
        assert fs_repo.get_profile("user:alice") is None
        assert fs_repo.list_recent_signals("user:alice", limit=10) == []
    finally:
        set_ei_repository_for_testing(None)
        reset_model_gateway_for_testing(None)
