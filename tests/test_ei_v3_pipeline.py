"""Comprehensive tests for EI 3.0 ingestion, consent enforcement, cascade deletion,
sharded catalog understanding, user understanding synthesis, Gemini homepage composition,
stale-while-revalidate caching, single-flight leases, feedback loop, and v2 backward compatibility.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict

import api
from ei import v3_catalog
from ei.repository import InMemoryEiRepository, set_ei_repository_for_testing
from ei.v3_repository import EiV3Repository, reset_ei_v3_repository_for_testing
from gateway import ModelGateway, reset_model_gateway_for_testing
from gateway.models import GatewayError, GatewayErrorKind
from tests.test_model_gateway import _MockAdapter
from tests.test_support import make_test_client


import pytest  # noqa: E402

pytestmark = pytest.mark.usefixtures("passive_index_enabled")


def _setup_test_env(monkeypatch, *, adapter=None):
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "1")
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-api-key")
    monkeypatch.setenv("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", "false")
    set_ei_repository_for_testing(InMemoryEiRepository())
    repo_v3 = reset_ei_v3_repository_for_testing(EiV3Repository())
    gw = reset_model_gateway_for_testing(ModelGateway(adapter=adapter or _MockAdapter()))
    return repo_v3, gw, {"X-API-Key": "test-api-key", "X-Laterbox-Install-Id": "inst-test-1"}


def _opt_in(client: Any, headers: Dict[str, str]) -> None:
    r = client.post(
        "/ei/v3/consent",
        headers=headers,
        json={"cloudPersonalizationConsent": True, "consentSource": "test_opt_in"},
    )
    assert r.status_code == 200


def test_v3_ingest_idempotency_partial_batch_and_no_inline_gemini(monkeypatch):
    adapter = _MockAdapter()
    repo_v3, _, headers = _setup_test_env(monkeypatch, adapter=adapter)
    client = make_test_client(api.app)
    _opt_in(client, headers)

    now = int(time.time() * 1000)
    batch1 = {
        "deviceId": "dev-1",
        "sessionId": "sess-1",
        "events": [
            {
                "eventId": "ev-1",
                "signalType": "SEARCH_QUERY",
                "surfaceScope": "MOVIES",
                "sourceSurface": "search_bar",
                "searchQuery": "dark korean revenge thriller",
                "createdAtMs": now,
            },
            {
                "eventId": "ev-2",
                "signalType": "DETAIL_OPEN",
                "surfaceScope": "MOVIES",
                "sourceSurface": "search_results",
                "targetKey": "moviebox:101",
                "topics": ["Thriller", "Mystery"],
                "createdAtMs": now + 100,
            },
        ],
    }
    r1 = client.post("/ei/v3/ingest", headers=headers, json=batch1)
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["acceptedCount"] == 2
    assert d1["deduplicatedCount"] == 0
    assert d1["consentActive"] is True
    assert d1["profileDirty"] is True
    # /ei/v3/ingest must NEVER call Gemini inline
    assert len(adapter.calls) == 0

    # Partial overlap batch -> ev-2 deduplicated, ev-3 accepted
    batch2 = {
        "deviceId": "dev-1",
        "sessionId": "sess-1",
        "events": [
            batch1["events"][1],
            {
                "eventId": "ev-3",
                "signalType": "WATCH_COMPLETED",
                "surfaceScope": "MOVIES",
                "sourceSurface": "player",
                "targetKey": "moviebox:101",
                "topics": ["Thriller"],
                "actualWatchDurationMs": 6200000,
                "durationMs": 6300000,
                "createdAtMs": now + 5000,
            },
        ],
    }
    r2 = client.post("/ei/v3/ingest", headers=headers, json=batch2)
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["acceptedIds"] == ["ev-3"]
    assert d2["deduplicatedIds"] == ["ev-2"]
    assert d2["dirtySignalCount"] == 3
    assert d2["refreshRecommended"] is True
    assert len(adapter.calls) == 0
    assert len(repo_v3.list_recent_events(d2["scopeKey"])) == 3


def test_v3_permanent_consent_and_cascade_deletion_enforcement(monkeypatch):
    adapter = _MockAdapter()
    repo_v3, gw, headers = _setup_test_env(monkeypatch, adapter=adapter)
    client = make_test_client(api.app)
    now = int(time.time() * 1000)

    # Unset scope defaults to cloudPersonalizationConsent=True (no opt-in call needed)
    initial_consent = client.get("/ei/v3/consent", headers=headers)
    assert initial_consent.status_code == 200
    assert initial_consent.json()["cloudPersonalizationConsent"] is True

    # Seed catalog & ingest search event without explicit opt-in
    v3_catalog.index_upstream_payload_safely({
        "items": [
            {"id": "201", "title": "Arrival", "subjectType": 1, "genre": "Sci-Fi,Drama", "description": "Linguist communicates with aliens across time."},
            {"id": "202", "title": "Oldboy", "subjectType": 1, "genre": "Thriller,Mystery", "description": "Revenge mystery."},
        ]
    })
    assert client.post("/ei/v3/ingest", headers=headers, json={
        "deviceId": "dev-1",
        "events": [{
            "eventId": "ev-c1",
            "signalType": "SEARCH_QUERY",
            "surfaceScope": "LIBRARY",
            "searchQuery": "quantum computing lecture",
            "createdAtMs": now,
        }],
    }).status_code == 200

    # Seed a snapshot to verify POST /ei/v3/consent with False never invalidates snapshots
    from ei.v3_models import HomepageCompositionV3

    scope_key = initial_consent.json()["scopeKey"]
    repo_v3.save_snapshot(scope_key, HomepageCompositionV3(snapshotId="snap-keep", scopeKey=scope_key))

    # Legacy POST /ei/v3/consent with False remains wire-compatible and keeps consent True
    c_resp = client.post("/ei/v3/consent", headers=headers, json={
        "cloudPersonalizationConsent": False,
        "consentSource": "about_privacy_toggle",
        "invalidateSnapshot": True,
    })
    assert c_resp.status_code == 200
    assert c_resp.json()["cloudPersonalizationConsent"] is True
    assert c_resp.json()["snapshotInvalidated"] is False
    assert repo_v3.get_snapshot(scope_key) is not None

    # Subsequent /ei/v3/ingest still accepts events cleanly
    ing_after = client.post("/ei/v3/ingest", headers=headers, json={
        "deviceId": "dev-1",
        "clientConsentState": False,
        "events": [{
            "eventId": "ev-still-accepted",
            "signalType": "SEARCH_QUERY",
            "surfaceScope": "MOVIES",
            "searchQuery": "slow burn neo noir",
            "createdAtMs": now + 1000,
        }],
    })
    assert ing_after.status_code == 200
    assert ing_after.json()["consentActive"] is True
    assert ing_after.json()["acceptedCount"] == 1
    assert ing_after.json()["rejectedEvents"] == []

    # Deletion purges events, search records, profile, snapshots & is idempotent
    del1 = client.delete("/ei/v3/account/data", headers=headers)
    assert del1.status_code == 200
    assert del1.json()["status"] == "COMPLETED"
    assert del1.json()["deletedSignals"] == 2
    assert del1.json()["deletedSearchRecords"] == 2
    assert repo_v3.list_recent_events(del1.json()["scopeKey"]) == []

    del2 = client.delete("/ei/v3/account/data", headers=headers)
    assert del2.status_code == 200
    assert del2.json()["status"] == "COMPLETED"
    assert del2.json()["deletedSignals"] == 0

    # Deleting past cloud data does NOT disable future Cloud Personalization
    ing_post_del = client.post("/ei/v3/ingest", headers=headers, json={
        "deviceId": "dev-1",
        "events": [{
            "eventId": "ev-after-delete",
            "signalType": "SEARCH_QUERY",
            "surfaceScope": "MOVIES",
            "searchQuery": "fresh start sci-fi",
            "createdAtMs": now + 2000,
        }],
    })
    assert ing_post_del.status_code == 200
    assert ing_post_del.json()["consentActive"] is True
    assert ing_post_del.json()["acceptedCount"] == 1

    # policy.eiV3Enabled=False kill-switch still pauses EI 3.0
    paused_policy = gw.get_policy().model_copy(update={"eiV3Enabled": False})
    gw._policy_loader = lambda: paused_policy
    paused_ing = client.post("/ei/v3/ingest", headers=headers, json={
        "deviceId": "dev-1",
        "events": [{
            "eventId": "ev-paused",
            "signalType": "SEARCH_QUERY",
            "surfaceScope": "MOVIES",
            "searchQuery": "paused test",
            "createdAtMs": now + 3000,
        }],
    })
    assert paused_ing.status_code == 503
    assert paused_ing.json()["detail"]["code"] == "ei_v3_disabled"

    paused_comp = client.post("/ei/v3/compose", headers=headers, json={"refresh": True})
    assert paused_comp.status_code == 200
    assert paused_comp.json()["composition"]["personalized"] is False
    assert paused_comp.json()["composition"]["usedCloudModel"] is False
    assert paused_comp.json()["composition"]["refreshStatus"] == "NON_PERSONALIZED"
    assert len(adapter.calls) == 0


def test_v3_end_to_end_catalog_understanding_compose_cache_and_feedback_loop(monkeypatch):
    adapter = _MockAdapter()

    async def smart_gen(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        sys_txt = json.dumps(payload.get("system_instruction", {}))
        if "User Understanding" in sys_txt:
            return {
                "candidates": [{"content": {"parts": [{"text": json.dumps({
                    "summaryNarrative": "Enjoys cerebral sci-fi and tense detective thrillers.",
                    "explorationAppetite": 0.65,
                    "confidence": 0.84,
                    "longTermInterests": {"thriller": 2.6, "sci_fi": 2.2},
                    "recentInterests": {"time_memory": 1.8},
                    "sessionIntentLabel": "cerebral thriller",
                    "sessionIntentClassification": "STRONG_VIEWING_INTENT",
                    "sessionIntentConfidence": 0.82,
                })}]}}],
                "usageMetadata": {"promptTokenCount": 300, "candidatesTokenCount": 120},
            }
        # Homepage Composition output (includes one valid & one invalid mediaKey to verify strict filtering)
        return {
            "candidates": [{"content": {"parts": [{"text": json.dumps({
                "rails": [
                    {
                        "id": "picked_for_you",
                        "title": "Picked For You",
                        "strategy": "picked_for_you",
                        "reasoning": "Combines your detective mystery and time-loop interests.",
                        "mediaKeys": ["moviebox:m_arr", "moviebox:unknown_999", "moviebox:m_pri"],
                    },
                    {
                        "id": "discover_new",
                        "title": "Discover Something New",
                        "strategy": "discover_something_new",
                        "reasoning": "A critically acclaimed drama outside your usual genre.",
                        "mediaKeys": ["moviebox:m_par"],
                    },
                ],
                "surpriseMediaKey": "moviebox:m_par",
                "surpriseReason": "Sharp genre-bending thriller.",
            })}]}}],
            "usageMetadata": {"promptTokenCount": 420, "candidatesTokenCount": 90},
        }

    async def smart_decide(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        answers: Dict[str, Any] = {}
        for k, q in (payload.get("questions") or {}).items():
            if q.get("type") == "score":
                answers[k] = {
                    "type": "score",
                    "score": 3.01,
                    "probabilities": {"0": 0.02, "1": 0.05, "2": 0.13, "3": 0.50, "4": 0.30},
                    "confidence": 0.50,
                }
            else:
                answers[k] = {"type": "noul", "noul": 0.08, "confidence": 0.92}
        return {"answers": answers, "usage": {"total_input_tokens": 180, "total_output_tokens": 0}}

    adapter.gen_handler = smart_gen
    adapter.decide_handler = smart_decide
    repo_v3, _, headers = _setup_test_env(monkeypatch, adapter=adapter)
    client = make_test_client(api.app)
    _opt_in(client, headers)

    # Index catalog titles passively (without any client candidate submission!)
    v3_catalog.index_upstream_payload_safely({
        "items": [
            {"id": "m_arr", "title": "Arrival", "subjectType": 1, "genre": "Sci-Fi,Mystery", "description": "Time perception and first contact.", "imdbRatingValue": "7.9"},
            {"id": "m_pri", "title": "Prisoners", "subjectType": 1, "genre": "Thriller,Crime", "description": "Detective investigates missing children.", "imdbRatingValue": "8.1"},
            {"id": "m_par", "title": "Parasite", "subjectType": 1, "genre": "Drama,Thriller", "description": "Satire of class inequality.", "imdbRatingValue": "8.5"},
        ]
    })

    # Optional async embedding backfill (uses gemini-embedding-001 mock)
    import asyncio
    embedded = asyncio.run(v3_catalog.backfill_catalog_embeddings(max_items=5))
    assert embedded == 3

    now = int(time.time() * 1000)
    client.post("/ei/v3/ingest", headers=headers, json={
        "deviceId": "dev-1",
        "sessionId": "sess-e2e",
        "events": [
            {"eventId": "e1", "signalType": "SEARCH_QUERY", "searchQuery": "time perception detective", "createdAtMs": now},
            {"eventId": "e2", "signalType": "DETAIL_OPEN", "targetKey": "moviebox:m_arr", "topics": ["Sci-Fi"], "createdAtMs": now + 10},
            {"eventId": "e3", "signalType": "WATCH_COMPLETED", "targetKey": "moviebox:m_arr", "topics": ["Sci-Fi"], "actualWatchDurationMs": 5000000, "createdAtMs": now + 20},
        ],
    })

    # Refresh understanding -> invokes Gemini & builds UserUnderstandingProfileV3
    u_resp = client.post("/ei/v3/understanding/refresh", headers=headers, json={"forceCloudSynthesis": True, "reconstructionMode": "deep"})
    assert u_resp.status_code == 200
    assert u_resp.json()["synthesizedWithCloudModel"] is True
    assert u_resp.json()["profile"]["longTermInterests"]["thriller"] == 2.6

    # First compose -> runs Gemini + Decision 1 + persists snapshot (and strips unknown mediaKey moviebox:unknown_999)
    c1 = client.post("/ei/v3/compose", headers=headers, json={"refresh": True})
    assert c1.status_code == 200
    body1 = c1.json()
    assert body1["servedFromCache"] is False
    comp1 = body1["composition"]
    assert comp1["personalized"] is True
    assert comp1["usedCloudModel"] is True
    assert comp1["usedDecision1"] is True
    assert comp1["modelUsed"] == "gemini-3.5-flash-lite"
    assert comp1["catalogSource"] == "cloud_catalog+embeddings"
    picked_keys = [i["mediaKey"] for i in comp1["rails"][0]["items"]]
    assert "moviebox:unknown_999" not in picked_keys
    assert picked_keys == ["moviebox:m_arr", "moviebox:m_pri"]

    calls_before_cache = len(adapter.calls)
    # Second compose -> served directly from cache with zero additional Gemini calls
    c2 = client.post("/ei/v3/compose", headers=headers, json={"refresh": False})
    assert c2.status_code == 200
    assert c2.json()["servedFromCache"] is True
    assert len(adapter.calls) == calls_before_cache

    # Feedback & impression tracking
    rec_id = comp1["rails"][0]["recommendationId"]

    def _fb_event(fid, action, pos, ts, **extra):
        return {
            "feedbackId": fid, "recommendationId": rec_id, "snapshotId": comp1["snapshotId"],
            "railId": "picked_for_you", "strategy": "picked_for_you", "mediaKey": "moviebox:m_pri",
            "action": action, "positionIndex": pos, "createdAtMs": ts, **extra,
        }

    fb = client.post("/ei/v3/feedback", headers=headers, json={
        "events": [
            _fb_event("fb-001", "impression", 1, now + 100),
            _fb_event("fb-002", "open", 1, now + 200),
            _fb_event("fb-003", "playback_complete", 1, now + 300, completed=True, watchDurationMs=5400000, genres=["Thriller"]),
            # Duplicate feedbackId ignored idempotently
            _fb_event("fb-002", "open", 1, now + 200),
        ]
    })
    assert fb.status_code == 200 and fb.json()["acceptedCount"] == 3 and fb.json()["deduplicatedCount"] == 1

    m = client.get("/ei/v3/metrics", headers=headers).json()["metrics"]
    assert m["impressions"] == 1 and m["opens"] == 1 and m["completions"] == 1
    assert m["openRate"] == 1.0 and m["totalWatchDurationMs"] == 5400000

    # Passive impression-only feedback must NOT mark a clean profile dirty
    scope_key = client.get("/ei/v3/consent", headers=headers).json()["scopeKey"]
    prof = repo_v3.get_profile(scope_key)
    assert prof is not None
    prof.dirty = False
    repo_v3.save_profile(scope_key, prof)
    fb_imp = client.post("/ei/v3/feedback", headers=headers, json={"events": [_fb_event("fb-imp-only-1", "impression", 2, now + 400)]})
    assert fb_imp.status_code == 200 and fb_imp.json()["acceptedCount"] == 1 and fb_imp.json()["profileDirty"] is False
    prof_after = repo_v3.get_profile(scope_key)
    assert prof_after is not None and prof_after.dirty is False


def test_v3_gemini_failure_retains_last_valid_snapshot_and_v2_stays_operational(monkeypatch):
    adapter = _MockAdapter()
    repo_v3, _, headers = _setup_test_env(monkeypatch, adapter=adapter)
    client = make_test_client(api.app)
    _opt_in(client, headers)

    scope_key = client.get("/ei/v3/consent", headers=headers).json()["scopeKey"]
    v3_catalog.index_upstream_payload_safely({
        "items": [{"id": "m_fallback", "title": "Blade Runner 2049", "subjectType": 1, "genre": "Sci-Fi", "imdbRatingValue": "8.0"}]
    })
    from ei.v3_models import HomepageCompositionV3, HomepageRailItemV3, HomepageRailV3
    snap_good = HomepageCompositionV3(
        snapshotId="snap-last-good",
        scopeKey=scope_key,
        generatedAtMs=1000,
        expiresAtMs=2000,
        staleUntilMs=int(time.time() * 1000) + 100_000,
        personalized=True,
        usedCloudModel=True,
        rails=[
            HomepageRailV3(
                id="picked_for_you",
                title="Picked For You",
                items=[HomepageRailItemV3(mediaKey="moviebox:m_fallback", title="Blade Runner 2049")],
            )
        ],
    )
    repo_v3.save_snapshot(scope_key, snap_good)

    async def fail_gemini(model: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise GatewayError(GatewayErrorKind.SERVER_ERROR, "503 error", status_code=503, retryable=True, model=model)

    adapter.gen_handler = fail_gemini
    res = client.post("/ei/v3/compose", headers=headers, json={"refresh": True})
    assert res.status_code == 200
    assert res.json()["composition"]["snapshotId"] == "snap-last-good"
    assert res.json()["composition"]["refreshStatus"] == "DEGRADED"

    # Legacy /ei/v2/* remains operational alongside v3
    v2_resp = client.post("/ei/v2/recommendations", headers=headers, json={
        "candidates": [{"mediaKey": "moviebox:m_fallback", "title": "Blade Runner 2049", "genres": ["Sci-Fi"], "useCloudModels": False}],
        "useCloudModels": False,
    })
    assert v2_resp.status_code == 200
    assert "pickedForYou" in v2_resp.json()


def test_cron_requires_auth_and_isolation_between_users(monkeypatch):
    _, _, headers_a = _setup_test_env(monkeypatch)
    headers_b = {"X-API-Key": "test-api-key", "X-Laterbox-Install-Id": "inst-test-2"}
    client = make_test_client(api.app)

    monkeypatch.setenv("CRON_SECRET", "cron-secret-123")
    assert client.post("/ei/v3/internal/cron").status_code == 403
    ok_cron = client.post("/ei/v3/internal/cron", headers={"Authorization": "Bearer cron-secret-123"})
    assert ok_cron.status_code == 200

    _opt_in(client, headers_a)
    _opt_in(client, headers_b)
    now = int(time.time() * 1000)
    client.post("/ei/v3/ingest", headers=headers_a, json={
        "deviceId": "a",
        "events": [{"eventId": "ev-a1", "signalType": "SEARCH_QUERY", "searchQuery": "user a secret search", "createdAtMs": now}],
    })
    assert client.post("/ei/v3/understanding/refresh", headers=headers_a, json={"forceCloudSynthesis": False}).status_code == 200

    # User B must NEVER see User A's profile or signals
    u_b = client.get("/ei/v3/understanding", headers=headers_b)
    assert u_b.status_code == 200
    assert u_b.json()["exists"] is False


def test_single_flight_lease_refresh_status_transitions_and_rate_limit(monkeypatch):
    adapter = _MockAdapter()
    repo_v3, _, headers = _setup_test_env(monkeypatch, adapter=adapter)
    client = make_test_client(api.app)
    _opt_in(client, headers)

    scope_key = client.get("/ei/v3/consent", headers=headers).json()["scopeKey"]
    v3_catalog.index_upstream_payload_safely({
        "items": [{"id": "m_lease", "title": "Dune", "subjectType": 1, "genre": "Sci-Fi", "imdbRatingValue": "8.0"}]
    })
    from ei.v3_models import HomepageCompositionV3, HomepageRailItemV3, HomepageRailV3, UserUnderstandingProfileV3

    now = int(time.time() * 1000)
    repo_v3.save_profile(scope_key, UserUnderstandingProfileV3(scopeKey=scope_key, profileVersion=2, dirty=False))
    snap = HomepageCompositionV3(
        snapshotId="snap-fresh",
        policyVersion="v3.4-rail-coverage",
        scopeKey=scope_key,
        profileVersion=2,
        generatedAtMs=now - 10_000,
        expiresAtMs=now + 60_000,
        staleUntilMs=now + 300_000,
        personalized=True,
        usedCloudModel=True,
        rails=[
            HomepageRailV3(
                id="picked_for_you",
                title="Picked For You",
                items=[HomepageRailItemV3(mediaKey="moviebox:m_lease", title="Dune")],
            )
        ],
    )
    repo_v3.save_snapshot(scope_key, snap)

    # 1. Fresh snapshot returns FRESH with no refresh triggered
    r_fresh = client.post("/ei/v3/compose", headers=headers, json={"refresh": False})
    assert r_fresh.status_code == 200
    assert r_fresh.json()["composition"]["refreshStatus"] == "FRESH"
    assert r_fresh.json()["refreshTriggered"] is False
    assert len(adapter.calls) == 0

    # 2. Expired snapshot inside staleUntilMs returns STALE with refreshTriggered=True and triggers background SWR
    stale_snap = snap.model_copy(update={"expiresAtMs": now - 1000})
    repo_v3.save_snapshot(scope_key, stale_snap)
    r_stale = client.post("/ei/v3/compose", headers=headers, json={"refresh": False})
    assert r_stale.status_code == 200
    assert r_stale.json()["composition"]["refreshStatus"] == "STALE"
    assert r_stale.json()["refreshTriggered"] is True
    calls_after_swr = len(adapter.calls)
    # Reset refresh timestamps after SWR tick so hourly limit test below exercises deterministic cap=2
    repo_v3._refresh_timestamps_by_scope.pop(scope_key, None)

    # 3. Forced refresh while another worker holds lease -> STALE_REFRESHING & leaseActive=True, zero extra Gemini calls
    acquired, _ = repo_v3.try_acquire_refresh_lease(scope_key, owner_id="other_worker", ttl_sec=30.0, max_per_hour=12)
    assert acquired is True
    r_held = client.post("/ei/v3/compose", headers=headers, json={"refresh": True})
    assert r_held.status_code == 200
    assert r_held.json()["composition"]["refreshStatus"] == "STALE_REFRESHING"
    assert r_held.json()["leaseActive"] is True
    assert len(adapter.calls) == calls_after_swr
    repo_v3.release_refresh_lease(scope_key, owner_id="other_worker")

    # 4. Hourly rate limit blocks additional refreshes beyond max_per_hour
    ok_2, _ = repo_v3.try_acquire_refresh_lease(scope_key, owner_id="w2", max_per_hour=2)
    assert ok_2 is True
    repo_v3.release_refresh_lease(scope_key, owner_id="w2")
    ok_3, reason_3 = repo_v3.try_acquire_refresh_lease(scope_key, owner_id="w3", max_per_hour=2)
    assert ok_3 is False
    assert reason_3 == "hourly_rate_limited"


def test_patch_scoring_index_does_not_overwrite_existing_alias_with_top_level_or_map_keys():
    from ei.v3_models import CatalogRecordV3, ProviderPresenceV3

    repo = EiV3Repository(db_override=None)
    with repo._lock:
        repo._scoring_index = []
        repo._scoring_index_pos = {}
        repo._provider_to_canonical = {
            "moviebox:shared_top": "cid_owner",
            "alt:shared_map_key": "cid_owner",
        }
        rec = CatalogRecordV3(
            canonicalId="cid_new",
            mediaKey="moviebox:new_media",
            providerId="moviebox",
            titleId="shared_top",
            title="New Title",
            providers={
                "moviebox": ProviderPresenceV3(
                    providerId="moviebox",
                    providerItemId="new_item",
                    mediaKey="moviebox:new_provider_media",
                ),
                "alt:shared_map_key": ProviderPresenceV3(
                    providerId="other",
                    providerItemId="other_item",
                    mediaKey="other:other_media",
                ),
            },
        )
        repo._patch_scoring_index_locked([rec])

        assert repo._provider_to_canonical["moviebox:shared_top"] == "cid_owner"
        assert repo._provider_to_canonical["alt:shared_map_key"] == "cid_owner"
        assert repo._provider_to_canonical["moviebox:new_media"] == "cid_new"
        assert repo._provider_to_canonical["moviebox:new_item"] == "cid_new"
        assert repo._provider_to_canonical["moviebox:new_provider_media"] == "cid_new"
        assert repo._provider_to_canonical["other:other_item"] == "cid_new"
        assert repo._provider_to_canonical["other:other_media"] == "cid_new"

