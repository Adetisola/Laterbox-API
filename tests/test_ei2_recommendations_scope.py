"""Regression tests for EI 2.0 surfaceScope isolation, facet bounds, and assistant context determinism."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict

from ei.models import (
    CloudUserProfile,
    EiSignalEvent,
    ExplicitTitleFeedbackRecord,
    MediaCatalogueItemInput,
    MediaContentProfileV2,
    RecommendationRequestV2,
    UserFacetRecord,
)
from ei.recommendations import _score_deterministic_candidate, compute_recommendations_v2
from ei.repository import InMemoryEiRepository, set_ei_repository_for_testing
from ei.user_understanding import (
    apply_deterministic_signals,
    build_controlled_assistant_context,
    synthesize_user_understanding,
)
from gateway import GatewayRuntimeConfig, ModelGateway, reset_model_gateway_for_testing


class _ScopedSynthesisAdapter:
    def __init__(self, payload: Dict[str, Any]) -> None:
        self._payload = payload

    def is_configured(self) -> bool:
        return True

    async def generate_content(self, *, model: str, payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
        _ = (model, payload, timeout_sec)
        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps(self._payload)}]}}],
            "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 50, "totalTokenCount": 100},
        }


def test_library_facets_do_not_contaminate_movies_scoring_and_explicit_titles_do_not_collide_with_genres() -> None:
    profile = CloudUserProfile(
        scopeKey="acct:test1",
        facets=[
            UserFacetRecord(
                facetKey="interest:library:comedy",
                facetType="ENDURING_INTEREST",
                surfaceScope="LIBRARY",
                displayLabel="Comedy",
                score=4.5,
                confidence=0.95,
            ),
            UserFacetRecord(
                facetKey="explicit:title:moviebox:999",
                facetType="EXPLICIT_DISLIKE",
                surfaceScope="MOVIES",
                displayLabel="Sci-Fi",
                score=-1.0,
                confidence=1.0,
            ),
            UserFacetRecord(
                facetKey="interest:movies:sci_fi",
                facetType="ENDURING_INTEREST",
                surfaceScope="MOVIES",
                displayLabel="Sci-Fi",
                score=2.0,
                confidence=0.9,
            ),
        ],
    )
    comedy_cand = MediaCatalogueItemInput(mediaKey="moviebox:1", title="Joke Hour", genres=["Comedy"])
    comedy_prof = MediaContentProfileV2(mediaKey="moviebox:1", metadataVersion="v1000", genres=["Comedy"])
    scifi_cand = MediaCatalogueItemInput(mediaKey="moviebox:2", title="Orbital Station", genres=["Sci-Fi"])
    scifi_prof = MediaContentProfileV2(mediaKey="moviebox:2", metadataVersion="v1000", genres=["Sci-Fi"])

    comedy_score, _, comedy_matched = _score_deterministic_candidate(
        comedy_cand,
        comedy_prof,
        profile,
        disliked_keys=set(),
        hidden_keys=set(),
        muted_keys=set(),
        session_exposure_counts={},
        surface_scope="MOVIES",
    )
    scifi_score, _, scifi_matched = _score_deterministic_candidate(
        scifi_cand,
        scifi_prof,
        profile,
        disliked_keys=set(),
        hidden_keys=set(),
        muted_keys=set(),
        session_exposure_counts={},
        surface_scope="MOVIES",
    )

    assert comedy_score == 0.0
    assert comedy_matched == []
    assert scifi_score > 0.35
    assert "genre:sci-fi" in scifi_matched

    # When querying LIBRARY surface, Library facet DOES apply and Movies-only facet does NOT
    lib_comedy_score, _, _ = _score_deterministic_candidate(
        comedy_cand,
        comedy_prof,
        profile,
        disliked_keys=set(),
        hidden_keys=set(),
        muted_keys=set(),
        session_exposure_counts={},
        surface_scope="LIBRARY",
    )
    assert lib_comedy_score > 0.5


def test_avoidance_and_negative_pacing_regional_and_cold_start_fatigue() -> None:
    profile = CloudUserProfile(
        scopeKey="acct:test2",
        pacingPreferences={"slow_burn": -1.4},
        regionalPreferences={"korean": -1.2},
        avoidancePreferences={"gore": 1.8},
    )
    cand = MediaCatalogueItemInput(mediaKey="moviebox:10", title="Slow Grim Film", genres=["Horror"])
    cprof = MediaContentProfileV2(
        mediaKey="moviebox:10",
        metadataVersion="v1000",
        genres=["Horror"],
        subgenres=["gore"],
        pacing="SLOW_BURN",
        regionalContext="Korean",
    )
    score, _, _ = _score_deterministic_candidate(
        cand,
        cprof,
        profile,
        disliked_keys=set(),
        hidden_keys=set(),
        muted_keys=set(),
        session_exposure_counts={},
        surface_scope="MOVIES",
    )
    assert score < -1.5

    # Cold-start (profile=None) still penalizes muted series & repeated session exposure
    cold_fresh, _, _ = _score_deterministic_candidate(
        cand,
        cprof,
        None,
        disliked_keys=set(),
        hidden_keys=set(),
        muted_keys=set(),
        session_exposure_counts={},
    )
    cold_fatigued, _, _ = _score_deterministic_candidate(
        cand,
        cprof,
        None,
        disliked_keys=set(),
        hidden_keys=set(),
        muted_keys={"moviebox:10"},
        session_exposure_counts={"moviebox:10": 3},
    )
    assert cold_fatigued < cold_fresh


def test_synthesis_preserves_library_surface_scope_and_isolates_media_maps() -> None:
    async def _run() -> None:
        repo = InMemoryEiRepository()
        set_ei_repository_for_testing(repo)
        fake_payload = {
            "narrativePreferences": {"unreliable_narrator": 1.4},
            "tonalPreferences": {"cerebral": 1.2},
            "characterDynamics": {},
            "pacingPreferences": {},
            "settingPreferences": {},
            "regionalPreferences": {},
            "avoidancePreferences": {},
            "inferredFacets": [
                {
                    "facetKey": "distributed_systems",
                    "facetType": "ENDURING_INTEREST",
                    "surfaceScope": "MOVIES",  # Even if LLM says MOVIES, sourceEventIds came from LIBRARY!
                    "displayLabel": "Distributed Systems",
                    "score": 1.9,
                    "confidence": 0.85,
                    "evidenceSummary": "Read systems docs.",
                    "sourceEventIds": ["ev_lib_1", "ev_lib_2"],
                }
            ],
            "summaryNarrative": "Interested in technical articles on distributed systems.",
        }
        gw = ModelGateway(
            adapter=_ScopedSynthesisAdapter(fake_payload),
            policy_loader=lambda: GatewayRuntimeConfig(),
        )
        reset_model_gateway_for_testing(gw)
        try:
            now = int(time.time() * 1000)
            events = [
                EiSignalEvent(
                    eventId="ev_lib_1",
                    signalType="LINK_READ",
                    surfaceScope="LIBRARY",
                    targetKey="link:1",
                    topics=["distributed systems", "comedy"],
                    isMediaCue=False,
                    createdAtMs=now,
                ),
                EiSignalEvent(
                    eventId="ev_lib_2",
                    signalType="LINK_SAVE",
                    surfaceScope="LIBRARY",
                    targetKey="link:2",
                    topics=["consensus"],
                    isMediaCue=False,
                    createdAtMs=now + 10,
                ),
            ]
            repo.ingest_signals("acct:lib_only", events)
            profile, cloud_used = await synthesize_user_understanding(
                "acct:lib_only",
                new_events=events,
                use_cloud_model=True,
            )
            assert cloud_used is True
            cloud_facet = next(f for f in profile.facets if "distributed_systems" in f.facetKey)
            assert cloud_facet.surfaceScope == "LIBRARY"
            # Pure library activity must not inject Movies-discovery narrative/tone vectors
            assert profile.narrativePreferences == {}
            assert profile.tonalPreferences == {}

            # Scoring a comedy movie under MOVIES must ignore LIBRARY reading facets
            movie_rec = await compute_recommendations_v2(
                "acct:lib_only",
                RecommendationRequestV2(
                    candidates=[MediaCatalogueItemInput(mediaKey="moviebox:55", title="Comedy Film", genres=["Comedy"])],
                    surfaceKey="movies_home",
                    useCloudModels=False,
                ),
            )
            assert movie_rec.pickedForYou[0].deterministicScore == 0.0
        finally:
            set_ei_repository_for_testing(None)
            reset_model_gateway_for_testing(None)

    asyncio.run(_run())


def test_facet_budget_never_exceeds_200_and_assistant_context_deterministic_without_starvation() -> None:
    now = int(time.time() * 1000)
    many_explicit = [
        ExplicitTitleFeedbackRecord(
            mediaKey=f"moviebox:t_{i}",
            title=f"Liked Title {i}",
            reaction="LIKE",
            updatedAtMs=now + i,
        )
        for i in range(40)
    ]
    many_inferred = [
        UserFacetRecord(
            facetKey=f"interest:movies:topic_{i}",
            facetType="ENDURING_INTEREST",
            surfaceScope="MOVIES",
            displayLabel=f"Topic {i}",
            score=0.5 + (i % 5) * 0.1,
            confidence=0.8,
            includeInAssistantContext=True,
            hasBehavioralEvidence=True,
            lastObservedAtMs=now,
        )
        for i in range(180)
    ]
    base = CloudUserProfile(
        scopeKey="acct:bounds",
        facets=many_inferred,
        explicitTitleFeedback=many_explicit,
        narrativePreferences={"puzzle_box": 1.2, "unreliable_narrator": 0.9},
        tonalPreferences={"cerebral": 1.5, "noir": 0.4},
    )
    updated = apply_deterministic_signals(base, [], now_ms=now + 1000)
    assert len(updated.facets) <= 180
    # Re-validate via Pydantic max_length=200
    revalidated = CloudUserProfile.model_validate(updated.model_dump())
    assert len(revalidated.facets) <= 200

    repo = InMemoryEiRepository()
    set_ei_repository_for_testing(repo)
    try:
        repo.save_profile("acct:bounds", revalidated)
        ctx1 = build_controlled_assistant_context("acct:bounds", personal_context_enabled=True, max_items=4)
        ctx2 = build_controlled_assistant_context("acct:bounds", personal_context_enabled=True, max_items=4)
        assert ctx1["permitted"] is True
        # Non-explicit interests are NOT starved by 40 EXPLICIT_LIKE facets
        assert len(ctx1["interests"]) == 4
        assert len(ctx1["explicitLikes"]) == 8
        # Deterministic ordering sorted by descending preference weight
        assert ctx1["tonalAndNarrativeCues"] == ["cerebral", "puzzle_box", "unreliable_narrator", "noir"]
        assert ctx1 == ctx2
    finally:
        set_ei_repository_for_testing(None)


def test_byw_isolates_anime_from_live_action_and_validates_anchors_with_fresh_seed() -> None:
    now = int(time.time() * 1000)
    repo = InMemoryEiRepository()
    set_ei_repository_for_testing(repo)
    try:
        # Stale stored profile had an old LIKE on a hidden/unwatched title
        repo.save_profile(
            "acct:byw_guard",
            CloudUserProfile(
                scopeKey="acct:byw_guard",
                explicitTitleFeedback=[
                    ExplicitTitleFeedbackRecord(
                        mediaKey="moviebox:old_liked",
                        title="Old Hidden Like",
                        reaction="LIKE",
                        genres=["Action"],
                        updatedAtMs=now - 10_000,
                    )
                ],
                updatedAtMs=now - 10_000,
            ),
        )
        # Pre-populate Chainsaw Man (anime), Jujutsu Kaisen (anime), and The Boys (live action dark action)
        csm = MediaContentProfileV2(
            mediaKey="moviebox:csm",
            title="Chainsaw Man",
            kind="tv_series",
            metadataVersion="v1000",
            genres=["Anime", "Action"],
            subgenres=["anime", "dark_fantasy"],
            narrativeThemes=["survival", "action_combat"],
            emotionalTone=["visceral", "gritty"],
            visualStyle="ANIMATED",
            audienceClass="MATURE",
            metadataQuality=0.95,
        )
        jjk = MediaContentProfileV2(
            mediaKey="moviebox:jjk",
            title="Jujutsu Kaisen",
            kind="tv_series",
            metadataVersion="v1000",
            genres=["Anime", "Action"],
            subgenres=["anime", "dark_fantasy"],
            narrativeThemes=["survival", "action_combat"],
            emotionalTone=["visceral", "gritty"],
            visualStyle="ANIMATED",
            audienceClass="MATURE",
            metadataQuality=0.95,
        )
        the_boys = MediaContentProfileV2(
            mediaKey="moviebox:boys",
            title="The Boys",
            kind="tv_series",
            metadataVersion="v1000",
            genres=["Action", "Drama", "Sci-Fi"],
            subgenres=["antihero", "satire"],
            narrativeThemes=["survival", "action_combat"],
            emotionalTone=["visceral", "gritty"],
            visualStyle="LIVE_ACTION",
            audienceClass="MATURE",
            metadataQuality=0.95,
        )
        for p in (csm, jjk, the_boys):
            repo.save_media_profile(p)

        async def _run() -> None:
            resp = await compute_recommendations_v2(
                "acct:byw_guard",
                RecommendationRequestV2(
                    candidates=[
                        MediaCatalogueItemInput(mediaKey="moviebox:csm", title="Chainsaw Man", kind="tv_series", genres=["Anime", "Action"]),
                        MediaCatalogueItemInput(mediaKey="moviebox:jjk", title="Jujutsu Kaisen", kind="tv_series", genres=["Anime", "Action"]),
                        MediaCatalogueItemInput(mediaKey="moviebox:boys", title="The Boys", kind="tv_series", genres=["Action", "Drama", "Sci-Fi"]),
                    ],
                    watchHistoryKeys=["moviebox:csm"],
                    hiddenKeys=["moviebox:old_liked"],
                    seedProfile=CloudUserProfile(
                        scopeKey="acct:byw_guard",
                        explicitTitleFeedback=[],
                        updatedAtMs=now,
                    ),
                    surfaceKey="movies_home",
                    useCloudModels=False,
                ),
            )
            assert len(resp.becauseYouWatchedGroups) == 1
            group = resp.becauseYouWatchedGroups[0]
            assert group.anchorMediaKey == "moviebox:csm"
            item_keys = [it.mediaKey for it in group.items]
            assert "moviebox:jjk" in item_keys
            assert "moviebox:boys" not in item_keys
            assert "moviebox:csm" not in item_keys

        asyncio.run(_run())
    finally:
        set_ei_repository_for_testing(None)

