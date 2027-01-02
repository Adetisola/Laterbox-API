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
from tests.test_support import InMemoryFirestoreDb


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


def _seeded_fs_db(collection: str, docs_by_id: Dict[str, Dict[str, Any]]) -> InMemoryFirestoreDb:
    return InMemoryFirestoreDb({collection: docs_by_id} if docs_by_id else {})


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
    fake_db = _seeded_fs_db("laterbox_ei_media_profiles", docs)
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
    fake_db = _seeded_fs_db("laterbox_ei_media_profiles", {})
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
    from concurrent.futures import ThreadPoolExecutor
    from ei.models import EiSignalEvent, UserFacetRecord

    fs_db = InMemoryFirestoreDb()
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
