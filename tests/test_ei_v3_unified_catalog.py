"""Comprehensive tests for Laterbox EI 3.0 Unified Content Intelligence Index,
canonical deduplication, MovieBox ingestion/hydration, provider availability & stream verification,
async Gemini enrichment + optional web grounding, incremental embeddings, and pure cloud composition.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List

from fastapi import HTTPException
from fastapi.testclient import TestClient

import api
from config import auth as config_auth
from config.models import AdminPrincipal
from ei import v3_catalog, v3_ingestion
from ei.repository import InMemoryEiRepository, set_ei_repository_for_testing
from ei.v3_models import (
    AdminCatalogSyncRequestV3,
    CatalogRecordV3,
    ProviderPresenceV3,
)
from ei.v3_repository import EiV3Repository, reset_ei_v3_repository_for_testing
from gateway import GatewayRuntimeConfig, ModelGateway, reset_model_gateway_for_testing
from tests.test_model_gateway import _MockAdapter


import pytest  # noqa: E402

pytestmark = pytest.mark.usefixtures("passive_index_enabled")


def _setup_env(monkeypatch, *, adapter=None, policy: GatewayRuntimeConfig | None = None):
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "1")
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-api-key")
    monkeypatch.setenv("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", "false")
    v3_ingestion.reset_ingestion_state_for_testing()
    set_ei_repository_for_testing(InMemoryEiRepository())
    repo = reset_ei_v3_repository_for_testing(EiV3Repository())
    pol_holder: List[GatewayRuntimeConfig] = [policy or GatewayRuntimeConfig()]
    gw = reset_model_gateway_for_testing(
        ModelGateway(adapter=adapter or _MockAdapter(), policy_loader=lambda: pol_holder[0])
    )
    gw._test_pol_holder = pol_holder  # type: ignore[attr-defined]
    return repo, gw, {"X-API-Key": "test-api-key", "X-Laterbox-Install-Id": "inst-cat-1"}


def test_canonical_deduplication_remake_isolation_and_cold_start_rebuild(monkeypatch):
    repo, _, _ = _setup_env(monkeypatch)

    # Same title from two providers with shared IMDB ID merges under canonicalId
    mb_interstellar = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "mb_901",
            "title": "Interstellar",
            "subject_type": 1,
            "imdb_id": "tt0816692",
            "release_date": "2014-11-07",
            "genres": ["Sci-Fi", "Drama"],
            "description": "Explorers travel through a wormhole in space to ensure humanity's survival.",
            "stars": [
                {"name": "Matthew McConaughey", "role": "Actor"},
                {"name": "Christopher Nolan", "role": "Director"},
            ],
            "duration": 10140,
            "imdb_rating": 8.7,
        },
        provider_id="moviebox",
        is_detail_payload=True,
    )
    alt_interstellar = v3_catalog.normalize_subject_to_catalog_record(
        {
            "id": "alt_55",
            "title": "Interstellar",
            "subjectType": 1,
            "imdbId": "tt0816692",
            "releaseDate": "2014-11-05",
            "genre": "Adventure",
        },
        provider_id="otherprov",
    )
    assert mb_interstellar is not None and alt_interstellar is not None
    assert mb_interstellar.canonicalId == "imdb:tt0816692"
    assert mb_interstellar.hydrationStatus == "COMPLETE"
    assert "Christopher Nolan" in mb_interstellar.directors
    assert "Matthew McConaughey" in mb_interstellar.cast
    assert "Space & Exploration" in mb_interstellar.themes

    # Remake & Series vs Movie isolation without external IDs
    dune_1984 = v3_catalog.normalize_subject_to_catalog_record(
        {"subject_id": "mb_d1", "title": "Dune", "subject_type": 1, "release_date": "1984-12-14"}
    )
    dune_2021 = v3_catalog.normalize_subject_to_catalog_record(
        {"subject_id": "mb_d2", "title": "Dune", "subject_type": 1, "release_date": "2021-10-22"}
    )
    dune_series = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "mb_d3",
            "title": "Dune",
            "subject_type": 2,
            "release_date": "2021-10-22",
            "seasons": [{"season": 1, "episode_count": 6, "all_ep": [1, 2, 3, 4, 5, 6]}],
        }
    )
    # Missing year & external ID -> falls back safely to provider key without colliding
    no_year_1 = v3_catalog.normalize_subject_to_catalog_record({"subject_id": "mb_ny1", "title": "Mirage", "subject_type": 1})
    no_year_2 = v3_catalog.normalize_subject_to_catalog_record({"subject_id": "mb_ny2", "title": "Mirage", "subject_type": 1})
    assert dune_1984 is not None and dune_2021 is not None and dune_series is not None
    assert dune_1984.canonicalId == "title:movie:dune:1984"
    assert dune_2021.canonicalId == "title:movie:dune:2021"
    assert dune_series.canonicalId == "title:series:dune:2021"
    assert dune_series.episodeCount == 6
    assert no_year_1 is not None and no_year_2 is not None
    assert no_year_1.canonicalId != no_year_2.canonicalId

    # Error payloads rejected safely
    assert v3_catalog.extract_catalog_records_from_payload({"error": "upstream failed"}) == []

    repo.upsert_catalog_records([mb_interstellar, alt_interstellar, dune_1984, dune_2021, dune_series])
    merged = repo.resolve_catalog_record("imdb:tt0816692")
    assert merged is not None
    assert set(merged.providers.keys()) == {"moviebox", "otherprov"}

    # Simulate cold-start lookup index rebuild from shards
    with repo._lock:
        repo._provider_to_canonical.clear()
        repo._ext_id_to_canonical.clear()
        repo._title_year_to_canonical.clear()
        repo._rebuild_catalog_indexes_locked()
    assert repo.resolve_canonical_id("moviebox:mb_901") == "imdb:tt0816692"
    assert repo.resolve_canonical_id("otherprov:alt_55") == "imdb:tt0816692"
    assert repo.resolve_canonical_id("moviebox:does_not_exist") is None
    assert repo.resolve_provider_item_id("imdb:tt0816692", "moviebox") == "mb_901"


def test_passive_stream_route_updates_availability_and_tolerates_transient_errors(monkeypatch):
    repo, _, headers = _setup_env(monkeypatch)
    v3_catalog.index_upstream_payload_safely(
        {
            "items": [
                {"id": "s_ok", "title": "Working Movie", "subjectType": 1, "releaseDate": "2023-01-01"},
                {"id": "s_429", "title": "Throttled Movie", "subjectType": 1, "releaseDate": "2023-02-01"},
                {"id": "s_404", "title": "Removed Movie", "subjectType": 1, "releaseDate": "2023-03-01"},
            ]
        }
    )

    class _FakeEngine:
        def resolve_streams_with_dub_fallback(self, subject_id: str, season: int = 0, episode: int = 0, detail_path=None):
            if subject_id == "s_ok":
                return {
                    "streams": [{"url": "https://cdn.example/video.mp4", "quality": "720p"}],
                    "markers": {},
                    "fallback_dub": None,
                    "fallback_dub_subject_id": None,
                }
            if subject_id == "s_429":
                raise HTTPException(status_code=429, detail="Rate limited", headers={"Retry-After": "12"})
            raise HTTPException(status_code=404, detail="Title not found")

    monkeypatch.setattr(api, "_get_engine", lambda: _FakeEngine())
    client = TestClient(api.app)

    assert client.get("/api/stream/s_ok", headers=headers).status_code == 200
    assert client.get("/api/stream/s_429", headers=headers).status_code == 429
    assert client.get("/api/stream/s_404", headers=headers).status_code == 404

    ok_rec = repo.resolve_catalog_record("moviebox:s_ok")
    r429 = repo.resolve_catalog_record("moviebox:s_429")
    r404 = repo.resolve_catalog_record("moviebox:s_404")
    assert ok_rec is not None and ok_rec.providers["moviebox"].streamStatus == "PLAYABLE"
    # Transient 429 must NEVER mark UNAVAILABLE
    assert r429 is not None and r429.providers["moviebox"].streamStatus == "UNKNOWN"
    assert r429.available is True
    # Confirmed 404 marks UNAVAILABLE and removes from available candidates
    assert r404 is not None and r404.providers["moviebox"].streamStatus == "UNAVAILABLE"
    assert r404.available is False


def test_multi_provider_availability_and_bounded_spot_verification(monkeypatch):
    repo, _, _ = _setup_env(monkeypatch)
    rec_multi = CatalogRecordV3(
        canonicalId="imdb:tt1111111",
        mediaKey="moviebox:mb_multi",
        title="Multi Provider Film",
        format="movie",
        contentType="movie",
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="mb_multi",
                mediaKey="moviebox:mb_multi",
                streamStatus="UNAVAILABLE",
                catalogAvailable=True,
                providerAvailable=True,
            ),
            "otherprov": ProviderPresenceV3(
                providerId="otherprov",
                providerItemId="op_multi",
                mediaKey="otherprov:op_multi",
                streamStatus="PLAYABLE",
                catalogAvailable=True,
                providerAvailable=True,
            ),
        },
        available=True,
    )
    repo.upsert_catalog_records([rec_multi])
    eligible, _ = asyncio.run(v3_catalog.retrieve_candidates_for_user(None, limit=10))
    assert any(r.canonicalId == "imdb:tt1111111" for r in eligible)

    # Spot verification checks bounded count and leaves untouched items UNKNOWN
    probe_recs = [
        v3_catalog.normalize_subject_to_catalog_record({"subject_id": f"pv_{i}", "title": f"Probe Title {i}", "subject_type": 1})
        for i in range(4)
    ]
    clean_probes = [r for r in probe_recs if r is not None]
    repo.upsert_catalog_records(clean_probes)

    calls: List[str] = []

    async def fake_checker(item_id: str, season: int = 0, episode: int = 0, detail_path=None):
        calls.append(item_id)
        if item_id == "pv_0":
            return {"streams": [{"url": "https://cdn/1.mp4"}]}
        raise HTTPException(status_code=502, detail="Transient upstream timeout")

    stats = asyncio.run(
        v3_ingestion.spot_verify_catalog_streams(clean_probes, max_checks=2, stream_checker=fake_checker)
    )
    assert stats["checked"] == 2
    assert len(calls) == 2
    assert repo.resolve_catalog_record("moviebox:pv_0").providers["moviebox"].streamStatus == "PLAYABLE"
    assert repo.resolve_catalog_record("moviebox:pv_1").providers["moviebox"].streamStatus == "UNKNOWN"


def test_resumable_catalog_sync_cursor_time_budget_and_concurrent_lock(monkeypatch):
    repo, _, _ = _setup_env(monkeypatch)
    seen_calls: List[tuple] = []

    async def fake_home():
        seen_calls.append(("home",))
        return {"items": [{"subjectId": "h1", "title": "Home Hit", "subjectType": 1, "genre": "Action"}]}

    async def fake_filter(channel_id: int, page: int, per_page: int, sort: str, genre=None):
        seen_calls.append(("filter", channel_id, page, sort, genre))
        return {
            "items": [
                {
                    "subject_id": f"c{channel_id}_p{page}_{i}",
                    "title": f"Catalog Title {channel_id} P{page} {i}",
                    "subject_type": channel_id,
                    "release_date": "2024-01-01",
                }
                for i in range(2)
            ],
            "has_more": page < 2,
        }

    async def fake_detail(subject_id: str):
        seen_calls.append(("detail", subject_id))
        return {
            "subject_id": subject_id,
            "title": f"Hydrated {subject_id}",
            "subject_type": 1,
            "description": "Deep hydrated synopsis about an espionage conspiracy.",
            "genres": ["Thriller", "Action"],
            "release_date": "2024-01-01",
            "stars": [{"name": "Jane Doe", "role": "Director"}],
        }

    # First bounded run: process 2 pages & hydrate 1 title -> persists cursor before yielding
    r1 = asyncio.run(
        v3_ingestion.run_catalog_sync_cycle(
            AdminCatalogSyncRequestV3(maxPages=2, maxHydrateItems=1, runEnrichment=False, runEmbeddings=False, verifyStreams=False),
            fetch_home=fake_home,
            fetch_filter=fake_filter,
            fetch_detail=fake_detail,
        )
    )
    assert r1.pagesProcessed == 2
    assert r1.detailsHydrated >= 1
    assert r1.status.cursor.sliceIndex >= 1

    # Distributed lock check while held by another worker
    locked, _ = repo.try_acquire_catalog_sync_lock("worker-other", ttl_sec=60.0)
    assert locked is True
    r_locked = asyncio.run(
        v3_ingestion.run_catalog_sync_cycle(
            AdminCatalogSyncRequestV3(maxPages=2, runEnrichment=False, runEmbeddings=False, verifyStreams=False),
            fetch_home=fake_home,
            fetch_filter=fake_filter,
            fetch_detail=fake_detail,
        )
    )
    assert r_locked.alreadyRunning is True
    assert r_locked.stoppedEarlyReason == "lock_held"
    repo.release_catalog_sync_lock("worker-other")

    # Second run resumes from persisted cursor (does not repeat ("home",))
    home_calls_before = sum(1 for c in seen_calls if c[0] == "home")
    r2 = asyncio.run(
        v3_ingestion.run_catalog_sync_cycle(
            AdminCatalogSyncRequestV3(maxPages=2, maxHydrateItems=0, runEnrichment=False, runEmbeddings=False, verifyStreams=False),
            fetch_home=fake_home,
            fetch_filter=fake_filter,
            fetch_detail=fake_detail,
        )
    )
    assert r2.pagesProcessed == 2
    assert sum(1 for c in seen_calls if c[0] == "home") == home_calls_before


def test_429_circuit_breaker_and_selective_enrichment_grounding_and_incremental_embeddings(monkeypatch):
    adapter = _MockAdapter()
    grounding_seen: List[bool] = []

    async def enrich_gen(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        has_search_tool = any("google_search" in t for t in (payload.get("tools") or []) if isinstance(t, dict))
        grounding_seen.append(has_search_tool)
        out = {
            "themes": ["Memory", "Identity"],
            "narrativeCharacteristics": ["Nonlinear"],
            "keywords": ["cerebral", "puzzle"],
            "franchiseStem": "",
            "briefSummary": "Mind-bending thriller about memory.",
            "confidence": 0.91,
        }
        cand: Dict[str, Any] = {"content": {"parts": [{"text": json.dumps(out)}]}}
        if has_search_tool:
            cand["groundingMetadata"] = {
                "groundingChunks": [{"web": {"uri": "https://example.org/film-context"}}]
            }
        return {"candidates": [cand], "usageMetadata": {"promptTokenCount": 80, "candidatesTokenCount": 40}}

    adapter.gen_handler = enrich_gen
    repo, gw, _ = _setup_env(monkeypatch, adapter=adapter)

    # 1. Upstream 429 triggers circuit breaker & RATE_LIMITED status safely
    async def err_home():
        raise HTTPException(status_code=429, detail="Rate limited", headers={"Retry-After": "10"})

    sync_429 = asyncio.run(
        v3_ingestion.run_catalog_sync_cycle(
            AdminCatalogSyncRequestV3(maxPages=2, runEnrichment=False, runEmbeddings=False, verifyStreams=False),
            fetch_home=err_home,
        )
    )
    assert sync_429.status.status == "RATE_LIMITED"
    assert sync_429.status.upstream429Count >= 1
    v3_ingestion.reset_ingestion_state_for_testing()

    # 2. Seed title -> enrich with web grounding OFF by default -> incremental embed -> mutate -> re-embed
    rec = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "enr_1",
            "title": "Memento",
            "subject_type": 1,
            "release_date": "2000-10-11",
            "genres": ["Thriller", "Mystery"],
            "popularityScore": 9.2,
        }
    )
    assert rec is not None
    repo.upsert_catalog_records([rec])

    # Default policy keeps web search grounding OFF
    assert gw.get_policy().catalogWebSearchGroundingEnabled is False
    enr1 = asyncio.run(v3_ingestion.enrich_catalog_records_selective(max_items=2))
    assert enr1["enriched"] == 1
    assert grounding_seen == [False]
    enriched_rec = repo.resolve_catalog_record("moviebox:enr_1")
    assert enriched_rec is not None
    assert enriched_rec.enrichmentStatus == "COMPLETED"
    assert "Memory" in enriched_rec.themes

    # Embed once -> 1 embedding call; repeat without metadata change -> 0 embedding calls!
    emb_count_1 = asyncio.run(v3_catalog.backfill_catalog_embeddings(max_items=5))
    assert emb_count_1 == 1
    emb_calls_after_1 = sum(1 for c in adapter.calls if c.get("op") == "embed")
    emb_count_2 = asyncio.run(v3_catalog.backfill_catalog_embeddings(max_items=5))
    assert emb_count_2 == 0
    assert sum(1 for c in adapter.calls if c.get("op") == "embed") == emb_calls_after_1

    # Updating synopsis / metadataVersion forces incremental re-embedding
    rec_v2 = v3_catalog.normalize_subject_to_catalog_record(
        {
            "subject_id": "enr_1",
            "title": "Memento",
            "subject_type": 1,
            "release_date": "2000-10-11",
            "genres": ["Thriller", "Mystery"],
            "description": "Updated director cut synopsis explaining investigative notes and polaroids.",
        }
    )
    assert rec_v2 is not None
    repo.upsert_catalog_records([rec_v2])
    emb_count_3 = asyncio.run(v3_catalog.backfill_catalog_embeddings(max_items=5))
    assert emb_count_3 == 1

    # Turning web search grounding ON passes google_search tool & preserves URI provenance without fabricating stream status
    pol = gw.get_policy().model_copy(update={"catalogWebSearchGroundingEnabled": True})
    gw._test_pol_holder[0] = pol  # type: ignore[attr-defined]
    rec_g = v3_catalog.normalize_subject_to_catalog_record(
        {"subject_id": "enr_2", "title": "Primer", "subject_type": 1, "release_date": "2004-10-08", "genres": ["Sci-Fi"]}
    )
    assert rec_g is not None
    repo.upsert_catalog_records([rec_g])
    asyncio.run(v3_ingestion.enrich_catalog_records_selective(max_items=2))
    assert grounding_seen[-1] is True
    r_g_after = repo.resolve_catalog_record("moviebox:enr_2")
    assert r_g_after is not None
    assert "https://example.org/film-context" in r_g_after.enrichmentSources
    assert r_g_after.providers["moviebox"].streamStatus == "UNKNOWN"


def test_pure_cloud_compose_zero_client_candidates_and_admin_endpoints(monkeypatch):
    repo, _, headers = _setup_env(monkeypatch)
    v3_catalog.index_upstream_payload_safely(
        {
            "items": [
                {"id": "pc_1", "title": "Sicario", "subjectType": 1, "genre": "Thriller,Crime", "imdbRatingValue": "7.7"},
                {"id": "pc_2", "title": "Drive", "subjectType": 1, "genre": "Crime,Drama", "imdbRatingValue": "7.8"},
            ]
        }
    )

    client = TestClient(api.app)
    # Auth required on admin endpoints
    assert client.get("/ei/v3/admin/catalog/status").status_code in (401, 403, 503)

    # Pure cloud compose with zero candidate payload from Android works out of the box
    comp = client.post("/ei/v3/compose", headers=headers, json={"refresh": True, "hiddenKeys": ["moviebox:pc_2"]})
    assert comp.status_code == 200
    body = comp.json()["composition"]
    assert body["catalogSource"] in ("cloud_catalog", "cloud_catalog+embeddings")
    all_keys = [i["mediaKey"] for rail in body["rails"] for i in rail["items"]]
    assert "moviebox:pc_2" not in all_keys
    assert "moviebox:pc_1" in all_keys

    # Admin catalog status & overview work when authenticated
    api.app.dependency_overrides[config_auth.require_admin_auth] = lambda: AdminPrincipal(
        uid="adm-test", email="admin@laterbox.app", auth_time=int(time.time())
    )
    try:
        st = client.get("/ei/v3/admin/catalog/status")
        assert st.status_code == 200
        assert st.json()["indexStats"]["totalRecords"] == 2

        ov = client.get("/config/v1/admin/ei/overview")
        assert ov.status_code == 200
        assert ov.json()["experienceIntelligenceV3"]["catalog"]["totalRecords"] == 2
    finally:
        api.app.dependency_overrides.clear()
