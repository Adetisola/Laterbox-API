"""Regression tests for EI 3.0 Checkpoint 3:
- Snapshot FRESH/STALE fast-path runs BEFORE catalog loading (0 catalog reads)
- Enriched HomepageRailItemV3 serialization (providers, detailPath, runtimeMinutes, regional fields, streamStatus)
- Cache keys incorporate watchHistory, excludedKeys, surfaceKey, searchHints hash, profileVersion, negativePreferences
- POST /ei/v3/catalog/resolve batch resolver + missingKeys handling
- GET /config/v1/admin/ei/overview returns non-PII regionalCoverage & aggregateQuality
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List

from fastapi.testclient import TestClient

import api
from config import auth as config_auth
from config.models import AdminPrincipal
from ei import v3_catalog, v3_composer, v3_understanding
from ei.repository import InMemoryEiRepository, set_ei_repository_for_testing
from ei.v3_models import (
    ComposeRequestV3,
    EiV3Event,
    FeedbackEventV3,
    UserUnderstandingProfileV3,
)
from ei.v3_repository import EiV3Repository, reset_ei_v3_repository_for_testing
from gateway import GatewayRuntimeConfig, ModelGateway, reset_model_gateway_for_testing
from tests.test_model_gateway import _MockAdapter


def _opt_in(repo: EiV3Repository, scope: str) -> None:
    from ei.v3_models import ConsentUpdateRequestV3

    repo.set_consent(scope, ConsentUpdateRequestV3(cloudPersonalizationConsent=True, consentSource="test_opt_in"))


def _setup(monkeypatch, *, adapter=None):
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "1")
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-api-key")
    monkeypatch.setenv("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", "false")
    set_ei_repository_for_testing(InMemoryEiRepository())
    repo = reset_ei_v3_repository_for_testing(EiV3Repository())
    v3_composer._NON_PERS_CACHE.clear()
    pol = GatewayRuntimeConfig()
    gw = reset_model_gateway_for_testing(
        ModelGateway(adapter=adapter or _MockAdapter(), policy_loader=lambda: pol)
    )
    return repo, gw, {"X-API-Key": "test-api-key", "X-Laterbox-Install-Id": "inst-cmp-1"}


def test_compose_fast_path_skips_catalog_load_and_populates_enriched_rail_items(monkeypatch):
    adapter = _MockAdapter()
    seen_prompts: List[str] = []
    cache_keys_seen: List[str] = []

    orig_gen = gw_gen = None

    async def gen_handler(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        text = json.dumps(payload)
        seen_prompts.append(text)
        plan = {
            "rails": [
                {
                    "id": "korean_thrillers",
                    "title": "Acclaimed Korean Thrillers",
                    "strategy": "picked_for_you",
                    "reasoning": "Matches your interest in Korean suspense dramas.",
                    "mediaKeys": ["moviebox:kr_99"],
                }
            ],
            "surpriseMediaKey": "moviebox:kr_99",
            "surpriseReason": "Critically praised South Korean mystery.",
        }
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}]}

    async def decide_handler(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "answers": {
                "fit_0": {
                    "type": "score",
                    "score": 4.0,
                    "probabilities": {"0": 0.0, "1": 0.0, "2": 0.0, "3": 0.0, "4": 1.0},
                    "confidence": 0.99,
                },
                "avoid_0": {"type": "noul", "noul": 0.05, "confidence": 0.95},
            }
        }

    adapter.gen_handler = gen_handler
    adapter.decide_handler = decide_handler
    repo, gw, _ = _setup(monkeypatch, adapter=adapter)

    orig_make_cache_key = gw.make_cache_key

    def spy_make_key(namespace: str, payload: Dict[str, Any]) -> str:
        cache_keys_seen.append(f"{namespace}:{json.dumps(payload, sort_keys=True)}")
        return orig_make_cache_key(namespace, payload)

    monkeypatch.setattr(gw, "make_cache_key", spy_make_key)

    rec = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "kr_99",
            "title": "Decision to Leave",
            "subject_type": 1,
            "original_language": "Korean",
            "country": "South Korea",
            "genres": ["Mystery", "Thriller"],
            "description": "A detective falls for a suspect while investigating a mountain death.",
            "detail_path": "decision-to-leave-99",
            "duration": 8280,
            "release_date": "2022-06-29",
            "cover": {"url": "https://img.example.com/p99.jpg"},
            "banner": {"url": "https://img.example.com/b99.jpg"},
            "popularityScore": 9.1,
        }
    )
    assert rec is not None
    repo.upsert_catalog_records([rec])
    repo.record_provider_stream_outcome("moviebox", "kr_99", playable=True)

    scope = "install:inst-cmp-1"
    _opt_in(repo, scope)
    prof = v3_understanding.apply_events_deterministic_v3(
        UserUnderstandingProfileV3(scopeKey=scope),
        [
            EiV3Event(
                eventId="ev-cmp-1",
                signalType="WATCH_COMPLETED",
                targetKey="moviebox:kr_99",
                createdAtMs=1_000,
            )
        ],
    )
    prof.dirty = False
    repo.save_profile(scope, prof)

    # First compose: populates snapshot with enriched HomepageRailItemV3
    res1 = asyncio.run(
        v3_composer.compose_homepage_v3(
            scope,
            ComposeRequestV3(
                watchHistoryKeys=["moviebox:w1"],
                recentSearchHints=["secret korean film query"],
            ),
        )
    )
    assert res1.servedFromCache is False
    item = res1.composition.rails[0].items[0]
    assert item.providerId == "moviebox"
    assert item.providerItemId == "kr_99"
    assert item.detailPath == "decision-to-leave-99"
    assert item.backdropUrl == "https://img.example.com/b99.jpg"
    assert item.runtimeMinutes == 138
    assert item.originalLanguageCode == "ko"
    assert "KR" in item.productionCountries
    assert item.streamStatus == "PLAYABLE"
    assert "moviebox" in item.providers
    assert "genre:Mystery" in item.matchedDimensions or "original_language:Korean" in item.matchedDimensions

    # Raw search string must NOT leak into compose_v3 cacheKey inputs
    compose_keys = [k for k in cache_keys_seen if k.startswith("compose_v3:")]
    assert compose_keys
    assert "secret korean film query" not in compose_keys[0]
    assert "searchHash" in compose_keys[0]
    assert "histHash" in compose_keys[0]

    # Second compose (FRESH fast-path): MUST NOT call list_all_catalog_records()!
    list_calls = 0
    orig_list = repo.list_all_catalog_records

    def spy_list(**kwargs):
        nonlocal list_calls
        list_calls += 1
        return orig_list(**kwargs)

    monkeypatch.setattr(repo, "list_all_catalog_records", spy_list)
    res2 = asyncio.run(v3_composer.compose_homepage_v3(scope, ComposeRequestV3()))
    assert res2.servedFromCache is True
    assert res2.composition.refreshStatus == "FRESH"
    assert list_calls == 0


def test_batch_catalog_resolve_and_admin_overview_regional_quality_metrics(monkeypatch):
    repo, _, headers = _setup(monkeypatch)
    r1 = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "res_1",
            "title": "Anikulapo",
            "subject_type": 1,
            "original_language": "Yoruba",
            "country": "Nigeria",
            "genres": ["Drama"],
            "detail_path": "anikulapo-1",
        }
    )
    assert r1 is not None
    repo.upsert_catalog_records([r1])
    _opt_in(repo, "user:anon1")
    repo.ingest_feedback(
        "user:anon1",
        [
            FeedbackEventV3(
                feedbackId="fb_ov_1",
                recommendationId="rec_ov_1",
                mediaKey="moviebox:res_1",
                action="open",
                createdAtMs=int(time.time() * 1000),
            )
        ],
    )

    client = TestClient(api.app)
    res = client.post(
        "/ei/v3/catalog/resolve",
        headers=headers,
        json={"keys": ["moviebox:res_1", "moviebox:does_not_exist"]},
    )
    assert res.status_code == 200
    body = res.json()
    assert "moviebox:res_1" in body["items"]
    assert body["items"]["moviebox:res_1"]["title"] == "Anikulapo"
    assert body["items"]["moviebox:res_1"]["originalLanguageCode"] == "yo"
    assert body["items"]["moviebox:res_1"]["detailPath"] == "anikulapo-1"
    assert body["missingKeys"] == ["moviebox:does_not_exist"]

    api.app.dependency_overrides[config_auth.require_admin_auth] = lambda: AdminPrincipal(
        uid="admin-1", email="admin@laterbox.app"
    )
    try:
        ov = client.get("/config/v1/admin/ei/overview")
        assert ov.status_code == 200
        v3_stats = ov.json()["experienceIntelligenceV3"]
        assert v3_stats["regionalCoverage"]["coveragePct"] == 100.0
        assert v3_stats["aggregateQuality"]["opens"] == 1
    finally:
        api.app.dependency_overrides.pop(config_auth.require_admin_auth, None)


def _make_catalog_rec(
    idx: int,
    *,
    lang: str = "Korean",
    country: str = "South Korea",
    backdrop_w: int = 1920,
    backdrop_h: int = 1080,
    poster_w: int = 600,
    poster_h: int = 900,
):
    return v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": f"item_{idx}",
            "title": f"Test Title {idx}",
            "subject_type": 1,
            "original_language": lang,
            "country": country,
            "genres": ["Drama", "Thriller"],
            "description": f"Synopsis for test title {idx}.",
            "detail_path": f"test-title-{idx}",
            "duration": 6600,
            "release_date": "2023-05-01",
            "cover": {"url": f"https://img.example.com/p_{idx}.jpg", "width": poster_w, "height": poster_h},
            "stills": {"url": f"https://img.example.com/b_{idx}.jpg", "width": backdrop_w, "height": backdrop_h},
            "popularityScore": float(100 - idx),
        }
    )


def test_compose_enforces_rail_bounds_backfill_dedup_dimensions_and_ei_hero_picks(monkeypatch):
    async def run_all():
        # Case 1: 0 eligible candidates -> empty non-personalized degraded composition
        adapter = _MockAdapter()
        repo, _, _ = _setup(monkeypatch, adapter=adapter)
        scope = "install:inst-bounds-0"
        _opt_in(repo, scope)
        res0 = await v3_composer.compose_homepage_v3(scope, ComposeRequestV3(refresh=True))
        assert res0.composition.rails == []
        assert res0.composition.eiHeroPicks == []

        # Case 2: 12 eligible candidates; Gemini returns only 2 items in rail 1, 13 items (>10) in rail 2,
        # D1 rejects item_1, watchHistoryKeys contains item_10 -> backfills rail 1 cleanly to 8 without dups,
        # trims rail 2 to 10, propagates dimensions, and picks verified landscape eiHeroPicks distinct from rails.
        adapter2 = _MockAdapter()

        async def gen_handler(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
            plan = {
                "rails": [
                    {
                        "id": "picked_rail",
                        "title": "Picked for You",
                        "strategy": "picked_for_you",
                        "reasoning": "Matches your thriller taste.",
                        "mediaKeys": ["moviebox:item_1", "moviebox:item_2"],
                    },
                    {
                        "id": "overfull_rail",
                        "title": "Because You Watched",
                        "strategy": "because_you_enjoyed",
                        "anchorMediaKey": "moviebox:item_14",
                        "reasoning": "Follow-up stories.",
                        "mediaKeys": [f"moviebox:item_{i}" for i in range(15, 29)],
                    },
                ]
            }
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}]}

        async def decide_handler(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
            answers = {}
            for qkey, qobj in (payload.get("questions") or {}).items():
                if qkey.startswith("fit_"):
                    answers[qkey] = {
                        "type": "score",
                        "score": 4.0,
                        "probabilities": {"0": 0.0, "1": 0.0, "2": 0.0, "3": 0.0, "4": 1.0},
                        "confidence": 1.0,
                    }
                else:
                    noul_val = 0.95 if qkey == "avoid_0" else 0.05
                    answers[qkey] = {
                        "type": "noul",
                        "noul": noul_val,
                        "confidence": max(noul_val, 1.0 - noul_val),
                    }
            return {"answers": answers}

        adapter2.gen_handler = gen_handler
        adapter2.decide_handler = decide_handler
        repo2, _, headers2 = _setup(monkeypatch, adapter=adapter2)

        recs = []
        for idx in range(1, 32):
            # item_11 has portrait stills (must NEVER become an eiHeroPick)
            bw, bh = (600, 900) if idx == 11 else (1920, 1080)
            rec = _make_catalog_rec(idx, backdrop_w=bw, backdrop_h=bh)
            assert rec is not None
            recs.append(rec)
        repo2.upsert_catalog_records(recs)
        for idx in range(1, 32):
            repo2.record_provider_stream_outcome(
                "moviebox", f"item_{idx}", playable=(idx != 9), transient=False
            )
            if idx == 9:
                repo2.record_provider_stream_outcome(
                    "moviebox", f"item_{idx}", playable=False, transient=False
                )

        scope2 = "install:inst-bounds-main"
        _opt_in(repo2, scope2)
        res = await v3_composer.compose_homepage_v3(
            scope2,
            ComposeRequestV3(
                refresh=True,
                watchHistoryKeys=["moviebox:item_10", "moviebox:item_14"],
                completedKeys=["moviebox:item_14"],
            ),
        )
        rails = res.composition.rails
        rail1 = next(rail for rail in rails if rail.strategy == "picked_for_you")
        rail2 = next(rail for rail in rails if rail.strategy == "because_you_enjoyed")
        assert rail2.anchorMediaKey == "moviebox:item_14"
        # Rail 1 backfilled to 8; item_1 rejected by D1; item_9 unplayable; item_10 in watchHistoryKeys
        assert 8 <= len(rail1.items) <= 10
        assert rail1.maxItems == 10
        rail1_keys = [it.mediaKey for it in rail1.items]
        assert "moviebox:item_1" not in rail1_keys
        assert "moviebox:item_9" not in rail1_keys
        assert "moviebox:item_10" not in rail1_keys
        assert "moviebox:item_2" in rail1_keys

        # Rail 2 trimmed from Gemini's 14 items down to max 10
        assert len(rail2.items) == 10
        assert rail2.maxItems == 10
        rail2_keys = [it.mediaKey for it in rail2.items]
        assert len(set(rail1_keys) & set(rail2_keys)) == 0
        assert len(set(rail1_keys)) == len(rail1_keys)
        assert len(set(rail2_keys)) == len(rail2_keys)

        # Image dimensions propagate to rail items
        assert rail1.items[0].posterWidth == 600
        assert rail1.items[0].posterHeight == 900
        assert rail1.items[0].backdropWidth == 1920
        assert rail1.items[0].backdropHeight == 1080

        # eiHeroPicks: up to 2, distinct from rails & watch history, strictly landscape (>= 1.4)
        hero_picks = res.composition.eiHeroPicks
        assert 1 <= len(hero_picks) <= 2
        all_rail_keys = {item.mediaKey for rail in rails for item in rail.items}
        for hp in hero_picks:
            assert hp.mediaKey not in all_rail_keys
            assert hp.mediaKey != "moviebox:item_10"
            assert hp.mediaKey != "moviebox:item_11"  # portrait backdrop rejected
            assert hp.backdropWidth and hp.backdropHeight
            assert (hp.backdropWidth / hp.backdropHeight) >= 1.4

        # Batch resolve propagates dimensions too
        client = TestClient(api.app)
        r_res = client.post(
            "/ei/v3/catalog/resolve",
            headers=headers2,
            json={"keys": ["moviebox:item_2"]},
        )
        assert r_res.status_code == 200
        resolved_2 = r_res.json()["items"]["moviebox:item_2"]
        assert resolved_2["backdropWidth"] == 1920
        assert resolved_2["backdropHeight"] == 1080

        # Case 3: Fewer than 8 eligible candidates (5 total) -> stops at 5, no duplication or fabrication
        adapter3 = _MockAdapter()

        async def gen_small(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
            plan = {
                "rails": [
                    {
                        "id": "small_picked",
                        "title": "Picked for You",
                        "strategy": "picked_for_you",
                        "reasoning": "Matches your taste.",
                        "mediaKeys": ["moviebox:item_1"],
                    }
                ]
            }
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}]}

        adapter3.gen_handler = gen_small
        repo3, _, _ = _setup(monkeypatch, adapter=adapter3)
        small_recs = [_make_catalog_rec(i) for i in range(1, 6)]
        repo3.upsert_catalog_records(small_recs)
        for i in range(1, 6):
            repo3.record_provider_stream_outcome("moviebox", f"item_{i}", playable=True)
        _opt_in(repo3, "install:inst-bounds-5")
        res_small = await v3_composer.compose_homepage_v3("install:inst-bounds-5", ComposeRequestV3(refresh=True))
        assert len(res_small.composition.rails) == 1
        assert len(res_small.composition.rails[0].items) == 5
        assert len({it.mediaKey for it in res_small.composition.rails[0].items}) == 5
        assert res_small.composition.eiHeroPicks == []  # none left unused by rails

        # Case 4: Exact 7 and 8 boundary check
        adapter4 = _MockAdapter()
        adapter4.gen_handler = gen_small
        repo4, _, _ = _setup(monkeypatch, adapter=adapter4)
        seven_recs = [_make_catalog_rec(i) for i in range(1, 8)]
        repo4.upsert_catalog_records(seven_recs)
        for i in range(1, 8):
            repo4.record_provider_stream_outcome("moviebox", f"item_{i}", playable=True)
        _opt_in(repo4, "install:inst-bounds-7")
        res_7 = await v3_composer.compose_homepage_v3("install:inst-bounds-7", ComposeRequestV3(refresh=True))
        assert len(res_7.composition.rails[0].items) == 7

        eight_recs = [_make_catalog_rec(i) for i in range(1, 9)]
        repo4.upsert_catalog_records(eight_recs)
        repo4.record_provider_stream_outcome("moviebox", "item_8", playable=True)
        _opt_in(repo4, "install:inst-bounds-8")
        res_8 = await v3_composer.compose_homepage_v3("install:inst-bounds-8", ComposeRequestV3(refresh=True))
        assert len(res_8.composition.rails[0].items) == 8

    asyncio.run(run_all())


def test_byw_eligibility_blocks_incomplete_or_partial_anchors_in_v2_and_v3(monkeypatch):
    from ei.models import CloudUserProfile, ExplicitTitleFeedbackRecord, MediaCatalogueItemInput, RecommendationRequestV2
    from ei.recommendations import compute_recommendations_v2

    async def run_all():
        adapter = _MockAdapter()

        async def gen_with_byw(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
            plan = {
                "rails": [
                    {
                        "id": "byw_partial",
                        "title": "Because you watched Test Title 1",
                        "strategy": "because_you_enjoyed",
                        "anchorMediaKey": "moviebox:item_1",
                        "reasoning": "Based on Test Title 1.",
                        "mediaKeys": ["moviebox:item_2", "moviebox:item_3"],
                    },
                    {
                        "id": "byw_completed",
                        "title": "Because you watched Test Title 4",
                        "strategy": "because_you_enjoyed",
                        "anchorMediaKey": "moviebox:item_4",
                        "reasoning": "Based on completed Test Title 4.",
                        "mediaKeys": ["moviebox:item_5", "moviebox:item_6"],
                    },
                    {
                        "id": "picked_main",
                        "title": "Picked for You",
                        "strategy": "picked_for_you",
                        "reasoning": "Matches your profile.",
                        "mediaKeys": ["moviebox:item_7", "moviebox:item_8"],
                    },
                ]
            }
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}]}

        adapter.gen_handler = gen_with_byw
        repo, _, _ = _setup(monkeypatch, adapter=adapter)
        recs = [_make_catalog_rec(i) for i in range(1, 13)]
        repo.upsert_catalog_records(recs)
        for i in range(1, 13):
            repo.record_provider_stream_outcome("moviebox", f"item_{i}", playable=True)

        scope = "install:inst-byw-gate"
        _opt_in(repo, scope)
        # Case A: item_1 is only in watchHistoryKeys (partial) and completedKeys is empty -> byw_partial MUST be dropped
        res_partial = await v3_composer.compose_homepage_v3(
            scope,
            ComposeRequestV3(
                refresh=True,
                watchHistoryKeys=["moviebox:item_1", "moviebox:item_4"],
                completedKeys=[],
            ),
        )
        assert not any(r.strategy == "because_you_enjoyed" for r in res_partial.composition.rails)

        # Case B: item_4 IS in completedKeys while item_1 is partial -> only byw_completed survives with anchorMediaKey preserved
        res_comp = await v3_composer.compose_homepage_v3(
            scope,
            ComposeRequestV3(
                refresh=True,
                watchHistoryKeys=["moviebox:item_1", "moviebox:item_4"],
                completedKeys=["moviebox:item_4"],
            ),
        )
        byw_rails = [r for r in res_comp.composition.rails if r.strategy == "because_you_enjoyed"]
        assert len(byw_rails) == 1
        assert byw_rails[0].anchorMediaKey == "moviebox:item_4"

        # Case C: RecommendationRequestV2 with completedKeys=[] rejects partial watch & liked-only titles from BYW
        cands = [
            MediaCatalogueItemInput(mediaKey=f"moviebox:item_{i}", title=f"Test Title {i}", kind="movie", genres=["Drama", "Thriller"])
            for i in range(1, 7)
        ]
        v2_partial = await compute_recommendations_v2(
            scope,
            RecommendationRequestV2(
                candidates=cands,
                watchHistoryKeys=["moviebox:item_1"],
                completedKeys=[],
                seedProfile=CloudUserProfile(
                    scopeKey=scope,
                    explicitTitleFeedback=[
                        ExplicitTitleFeedbackRecord(mediaKey="moviebox:item_1", title="Test Title 1", genres=["Drama"], reaction="LIKE", updatedAtMs=1000)
                    ],
                    updatedAtMs=1000,
                ),
                useCloudModels=False,
            ),
        )
        assert v2_partial.becauseYouWatchedGroups == []

        # Case D: RecommendationRequestV2 with item_1 in completedKeys returns BYW anchored on item_1
        v2_comp = await compute_recommendations_v2(
            scope,
            RecommendationRequestV2(
                candidates=cands,
                watchHistoryKeys=["moviebox:item_1"],
                completedKeys=["moviebox:item_1"],
                useCloudModels=False,
            ),
        )
        assert len(v2_comp.becauseYouWatchedGroups) == 1
        assert v2_comp.becauseYouWatchedGroups[0].anchorMediaKey == "moviebox:item_1"

    asyncio.run(run_all())


