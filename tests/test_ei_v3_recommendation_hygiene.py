"""Regression tests for EI v3 recommendation hygiene, playability feedback,
active >=3-episode series anchors, exploration retrieval, reserve items, and freshness rotation."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from ei import v3_catalog, v3_composer, v3_ingestion
from ei.repository import InMemoryEiRepository, set_ei_repository_for_testing
from ei.v3_models import (
    CatalogRecordV3,
    ComposeRequestV3,
    EiV3Event,
    ProviderPresenceV3,
    RegionalPreferenceEntryV3,
    UserUnderstandingProfileV3,
)
from ei.v3_repository import EiV3Repository, reset_ei_v3_repository_for_testing
from gateway import GatewayRuntimeConfig, ModelGateway, reset_model_gateway_for_testing
from storage.sqlite_firestore import SqliteFirestoreClient
from tests.test_model_gateway import _MockAdapter


def _setup(monkeypatch, tmp_path: Path, adapter: _MockAdapter | None = None):
    monkeypatch.setenv("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", "false")
    v3_ingestion.reset_ingestion_state_for_testing()
    set_ei_repository_for_testing(InMemoryEiRepository())
    db = SqliteFirestoreClient(str(tmp_path / "ei_hygiene_test.db"))
    repo = reset_ei_v3_repository_for_testing(EiV3Repository(db_override=db))
    pol = GatewayRuntimeConfig()
    gw = reset_model_gateway_for_testing(
        ModelGateway(adapter=adapter or _MockAdapter(), policy_loader=lambda: pol)
    )
    return db, repo, gw


def _make_rec(
    sid: str,
    title: str,
    *,
    content_type: str = "movie",
    genres: List[str] = ("Drama",),
    release_date: str = "2024-05-10",
    release_year: int = 2024,
    popularity: float = 50.0,
    rating: float = 7.8,
    orig_lang: str = "en",
    country: str = "US",
    clusters: List[str] = ("HOLLYWOOD",),
    playable: bool = False,
    has_resource: bool | None = True,
    backdrop: bool = False,
) -> CatalogRecordV3:
    mk = f"moviebox:{sid}"
    status = "UNAVAILABLE" if has_resource is False else ("PLAYABLE" if playable else "UNKNOWN")
    return CatalogRecordV3(
        canonicalId=f"title:{content_type}:{title.lower().replace(' ', '_')}:{release_year}",
        mediaKey=mk,
        providerId="moviebox",
        titleId=sid,
        title=title,
        normalizedTitle=title.lower(),
        contentType=content_type,
        format=content_type,
        genres=list(genres),
        releaseDate=release_date,
        releaseYear=release_year,
        originalLanguageCode=orig_lang,
        productionCountries=[country],
        cinemaIndustryClusters=list(clusters),
        popularityScore=popularity,
        imdbRating=rating,
        hydrationStatus="COMPLETE",
        available=(has_resource is not False),
        posterUrl=f"https://img.example.com/{sid}.jpg",
        backdropUrl=f"https://img.example.com/{sid}_bg.jpg" if backdrop else "",
        backdropWidth=1280 if backdrop else None,
        backdropHeight=720 if backdrop else None,
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId=sid,
                mediaKey=mk,
                catalogAvailable=True,
                providerAvailable=True,
                streamStatus=status,
                lastFailureCategory="no_resource" if has_resource is False else "",
                hasResourceFlag=has_resource,
            )
        },
    )


def test_has_resource_false_and_future_unreleased_filtered_and_auto_recovers(monkeypatch, tmp_path):
    _, repo, _ = _setup(monkeypatch, tmp_path)

    no_res_rec = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "nores_1",
            "title": "Upcoming Placeholder",
            "subject_type": 1,
            "release_date": "2024-06-01",
            "genre": "Drama",
            "has_resource": False,
        }
    )
    future_rec = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "future_1",
            "title": "Far Future Blockbuster",
            "subject_type": 1,
            "release_date": "2099-11-13",
            "genre": "Adventure",
            "has_resource": True,
        }
    )
    good_rec = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "good_1",
            "title": "Playable Classic",
            "subject_type": 1,
            "release_date": "2024-06-01",
            "genre": "Drama",
            "has_resource": True,
        }
    )
    assert no_res_rec is not None and no_res_rec.available is False
    assert no_res_rec.providers["moviebox"].streamStatus == "UNAVAILABLE"
    assert future_rec is not None and good_rec is not None

    repo.upsert_catalog_records([no_res_rec, future_rec, good_rec])

    cands, _ = asyncio.run(
        v3_catalog.retrieve_candidates_for_user(None, limit=20, use_semantic_embeddings=False)
    )
    ids = {c.titleId for c in cands}
    assert ids == {"good_1"}

    # Auto-recovery when MovieBox later flips has_resource=True
    recovered_raw = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "nores_1",
            "title": "Upcoming Placeholder",
            "subject_type": 1,
            "release_date": "2024-06-01",
            "genre": "Drama",
            "has_resource": True,
        }
    )
    assert recovered_raw is not None
    repo.upsert_catalog_records([recovered_raw])
    reloaded = repo.resolve_catalog_record("moviebox:nores_1")
    assert reloaded is not None
    assert reloaded.available is True
    assert reloaded.providers["moviebox"].streamStatus == "UNKNOWN"


def test_empty_streams_two_failure_threshold_and_24h_ttl_recovery(monkeypatch, tmp_path):
    _, repo, _ = _setup(monkeypatch, tmp_path)
    rec = _make_rec("hh_1", "Heartbreak High", content_type="series", genres=["Comedy", "Drama"])
    repo.upsert_catalog_records([rec])

    # 1st clean empty_streams failure -> stays UNKNOWN (no ban on single upstream blip)
    after_1 = repo.record_provider_stream_outcome(
        "moviebox", "hh_1", playable=False, failure_category="empty_streams", transient=False
    )
    assert after_1 is not None
    assert after_1.providers["moviebox"].streamStatus == "UNKNOWN"
    assert after_1.providers["moviebox"].consecutiveEmptyFailures == 1
    assert after_1.available is True

    # 2nd clean empty_streams failure -> transitions to UNAVAILABLE
    after_2 = repo.record_provider_stream_outcome(
        "moviebox", "hh_1", playable=False, failure_category="empty_streams", transient=False
    )
    assert after_2 is not None
    assert after_2.providers["moviebox"].streamStatus == "UNAVAILABLE"
    assert after_2.available is False

    # Immediately excluded from retrieval
    cands_now, _ = asyncio.run(
        v3_catalog.retrieve_candidates_for_user(None, limit=10, use_semantic_embeddings=False)
    )
    assert all(c.titleId != "hh_1" for c in cands_now)

    # Simulate 25h elapsed -> 24h retry TTL allows automatic re-eligibility
    expired_copy = after_2.model_copy(deep=True)
    expired_copy.providers["moviebox"].streamVerifiedAtMs = int(time.time() * 1000) - (25 * 3600 * 1000)
    ok_after_ttl, tier = v3_catalog.is_record_eligible_for_recommendation(expired_copy)
    assert ok_after_ttl is True and tier == 1


def test_cam_excluded_from_picked_hero_and_exploration_and_exposure_rotates(monkeypatch, tmp_path):
    _, repo, _ = _setup(monkeypatch, tmp_path)
    records = [
        _make_rec("cam_1", "New Action Movie[CAM]", genres=["Action"], popularity=999.0, rating=9.0, backdrop=True),
        _make_rec("hd_1", "Clean Action One", genres=["Action"], popularity=200.0, rating=8.2, playable=True, backdrop=True),
        _make_rec("hd_2", "Clean Action Two", genres=["Action"], popularity=195.0, rating=8.1, playable=True, backdrop=True),
        _make_rec("gem_1", "Hidden Sci-Fi Gem", genres=["Sci-Fi"], popularity=25.0, rating=8.6, playable=True),
    ]
    repo.upsert_catalog_records(records)

    profile = UserUnderstandingProfileV3(scopeKey="u_rot", longTermInterests={"action": 1.6})

    # [CAM] demoted below clean HD titles in retrieval
    cands_1, _ = asyncio.run(
        v3_catalog.retrieve_candidates_for_user(profile, limit=4, use_semantic_embeddings=False)
    )
    assert cands_1[0].titleId == "hd_1"
    assert cands_1[-1].titleId == "cam_1"

    # Freshness rotation demotes recently exposed unclicked hd_1 below fresh hd_2
    cands_2, _ = asyncio.run(
        v3_catalog.retrieve_candidates_for_user(
            profile,
            recent_exposed_keys=["moviebox:hd_1"],
            limit=4,
            use_semantic_embeddings=False,
        )
    )
    assert cands_2[0].titleId == "hd_2"

    # Exploration retrieval completely excludes [CAM]
    expl = v3_catalog.retrieve_exploration_candidates_for_user(profile, limit=10)
    assert all(c.titleId != "cam_1" for c in expl)
    assert any(c.titleId == "gem_1" for c in expl)


def test_active_3ep_series_anchor_and_reserve_items_populated(monkeypatch, tmp_path):
    async def gen_handler(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        plan = {
            "rails": [
                {
                    "id": "picked_for_you",
                    "title": "Picked For You",
                    "strategy": "picked_for_you",
                    "reasoning": "Matches your crime and drama taste.",
                    "mediaKeys": ["moviebox:cam_bad", "moviebox:c_1", "moviebox:c_2"],
                },
                {
                    "id": "discover_new",
                    "title": "Discover Something New",
                    "strategy": "discover_something_new",
                    "reasoning": "Fresh critically acclaimed picks.",
                    "mediaKeys": ["moviebox:c_3"],
                },
            ]
        }
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}]}

    adapter = _MockAdapter()
    adapter.gen_handler = gen_handler
    _, repo, _ = _setup(monkeypatch, tmp_path, adapter=adapter)

    # Seed an active TV series ("The Mentalist") + 28 diverse playable titles + 1 [CAM]
    records: List[CatalogRecordV3] = [
        _make_rec(
            "mentalist",
            "The Mentalist",
            content_type="series",
            genres=["Crime", "Mystery", "Drama"],
            popularity=120.0,
            rating=8.2,
            playable=True,
        ),
        _make_rec("cam_bad", "Leaked Thriller[CAM]", genres=["Crime", "Drama"], popularity=900.0, rating=8.5, backdrop=True),
    ]
    genres_cycle = [
        ["Crime", "Mystery"],
        ["Drama", "Thriller"],
        ["Sci-Fi", "Mystery"],
        ["Comedy", "Drama"],
        ["Documentary", "History"],
        ["Romance", "Drama"],
    ]
    for i in range(1, 29):
        records.append(
            _make_rec(
                f"c_{i}",
                f"Catalog Title {i}",
                content_type="series" if i <= 14 else "movie",
                genres=genres_cycle[i % len(genres_cycle)],
                popularity=100.0 - i,
                rating=7.5 + (i % 5) * 0.2,
                playable=True,
                backdrop=True,
            )
        )
    repo.upsert_catalog_records(records)

    from ei.v3_models import ConsentUpdateRequestV3

    scope = "user:active_series_tester"
    repo.set_consent(
        scope,
        ConsentUpdateRequestV3(cloudPersonalizationConsent=True, consentSource="test_opt_in"),
    )

    prof = UserUnderstandingProfileV3(
        scopeKey=scope,
        longTermInterests={"crime": 1.6, "mystery": 1.4, "drama": 1.2},
        originalLanguagePreferences={"en": RegionalPreferenceEntryV3(weight=1.4, confidence=0.9)},
    )
    repo.save_profile(scope, prof)

    # Record 3 completed episodes of The Mentalist
    now_ms = int(time.time() * 1000)
    repo.ingest_events(
        scope,
        [
            EiV3Event(
                eventId=f"ep_done_{ep}",
                signalType="WATCH_COMPLETED",
                targetKey="moviebox:mentalist",
                seasonNumber=1,
                episodeNumber=ep,
                createdAtMs=now_ms - (4 - ep) * 1000,
            )
            for ep in (1, 2, 3)
        ],
    )

    res = asyncio.run(
        v3_composer.compose_homepage_v3(
            scope,
            ComposeRequestV3(
                refresh=True,
                watchHistoryKeys=["moviebox:mentalist"],
                completedKeys=[],
                activeSeriesAnchorKeys=["moviebox:mentalist"],
            ),
        )
    )
    comp = res.composition
    assert comp.rails

    # Picked For You must exclude [CAM], be backfilled to >=8, and include reserveItems
    picked = next(r for r in comp.rails if r.strategy == "picked_for_you")
    assert all("CAM" not in it.title for it in picked.items)
    assert len(picked.items) >= 8
    assert len(picked.reserveItems) >= 4

    # Discover Something New must NOT stay at 1 item (full SQLite exploration backfill + reserves)
    disc = next(r for r in comp.rails if r.strategy == "discover_something_new")
    assert len(disc.items) >= 8
    assert len(disc.reserveItems) >= 3

    # Active >=3-episode series must surface a "Because You're Watching The Mentalist" rail
    watching_rails = [r for r in comp.rails if r.title == "Because You're Watching The Mentalist"]
    assert len(watching_rails) == 1
    assert len(watching_rails[0].items) >= 4
    assert all(it.mediaKey != "moviebox:mentalist" for it in watching_rails[0].items)

    # Hero picks must exclude [CAM]
    assert all("CAM" not in h.title for h in comp.eiHeroPicks)


def test_picked_for_you_balances_unfamiliar_origin_in_model_picks_and_backfill(monkeypatch, tmp_path):
    chinese = [
        _make_rec(f"cn_{i}", f"Chinese Thriller {i}", orig_lang="zh", country="CN", clusters=["C_DRAMA"],
                  genres=["Thriller"], playable=True, popularity=200 - i)
        for i in range(12)
    ]
    other = [
        _make_rec(f"us_{i}", f"American Thriller {i}", genres=["Thriller"], playable=True)
        for i in range(12)
    ]

    async def gen_handler(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        plan = {
            "rails": [{
                "id": "picked_for_you",
                "title": "Picked For You",
                "strategy": "picked_for_you",
                "reasoning": "Thrillers with suspenseful plots.",
                "mediaKeys": [item.mediaKey for item in chinese[:10]],
            }]
        }
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}]}

    adapter = _MockAdapter()
    adapter.gen_handler = gen_handler
    _, repo, _ = _setup(monkeypatch, tmp_path, adapter=adapter)
    repo.upsert_catalog_records(chinese + other)
    eligible_affinity = RegionalPreferenceEntryV3(weight=1.5, confidence=0.9, evidenceCount=3)

    for language, country, expected_zh in (("en", "US", 4), ("zh", "CN", 10), ("", "", 4)):
        scope = f"user:thriller_{language}"
        repo.save_profile(scope, UserUnderstandingProfileV3(
            scopeKey=scope,
            longTermInterests={"thriller": 1.6},
            originalLanguagePreferences={language: eligible_affinity} if language else {},
            productionCountryPreferences={country: eligible_affinity} if country else {},
        ))
        response = asyncio.run(v3_composer.compose_homepage_v3(scope, ComposeRequestV3(refresh=True)))
        rail = next(r for r in response.composition.rails if r.strategy == "picked_for_you")
        assert len(rail.items) >= 8
        assert sum(item.originalLanguageCode == "zh" for item in rail.items) == expected_zh
        if language != "zh":
            assert sum(item.originalLanguageCode == "zh" for item in rail.reserveItems) <= 3
            assert len(rail.reserveItems) == 6

    scope = "user:thriller_en"
    snapshot = repo.get_snapshot(scope)
    assert snapshot is not None
    repo.save_snapshot(scope, snapshot.model_copy(update={"policyVersion": "v3.1-retention"}))
    updated = asyncio.run(v3_composer.compose_homepage_v3(scope, ComposeRequestV3()))
    assert not updated.servedFromCache
    assert updated.composition.policyVersion == "v3.3-candidate-coverage"

    scope = "user:thriller_sparse"
    repo.save_profile(scope, UserUnderstandingProfileV3(
        scopeKey=scope, longTermInterests={"thriller": 1.6},
    ))
    response = asyncio.run(v3_composer.compose_homepage_v3(
        scope, ComposeRequestV3(refresh=True, hiddenKeys=[item.mediaKey for item in other[1:]]),
    ))
    rail = next(r for r in response.composition.rails if r.strategy == "picked_for_you")
    assert len(rail.items) == 8
    assert any(item.originalLanguageCode == "en" for item in rail.items)
