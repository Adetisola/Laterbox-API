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
